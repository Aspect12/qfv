//! H30's stamps of a batch handed to Vulkan
//! ([`sparse_narrow_wait_on`](crate::mem::sparse::sparse_narrow_wait_on)): which
//! pool pages it may touch, for the remaps of later releases.
//!
//! The ranges are put in order before the pool is locked. The submitter owes a
//! batch its stamps only until the next flush of the pool's binds
//! (`submit::stamps_after_on`).

use victory_mem::{PAGE, Range};

use super::{MemRelease, Prepared, lock_pool, stamp_unpinned};
use crate::list::Recorded;
use crate::mem::sparse::many::{Names, Spans, join};
use crate::mem::sparse::{POOL_BASE, POOL_SIZE};

/// The pool pages of `[off, off + len)`.
fn pages(off: u64, len: u64) -> (u64, u64) {
    (off / PAGE * PAGE, (off + len).next_multiple_of(PAGE))
}

/// What the release prelude of `p` touches through pool offsets: its copies,
/// zero fills, moves and card reads. In order, apart.
pub(crate) fn own_spans(p: &Prepared) -> Spans {
    let mut out: Spans = p
        .copies
        .iter()
        .filter(|c| c.len > 0)
        .map(|c| pages(c.dst_offset, c.len))
        .collect();
    out.extend(p.zeros.iter().map(|&z| pages(z, PAGE)));
    for m in &p.moves {
        out.extend([pages(m.src_offset, PAGE), pages(m.dst_offset, PAGE)]);
    }
    let read = p.base.iter().map(|b| &b.pages);
    for of in read.chain(p.audit.iter().map(|a| &a.pages)) {
        out.extend(of.iter().map(|&(_, o)| pages(o, PAGE)));
    }
    join(&mut out);
    out
}

/// The pool pages of the title `ranges` into `out`.
fn title_spans(ranges: &[Range], out: &mut Spans) {
    for r in ranges {
        #[allow(clippy::unnecessary_min_or_max)]
        let s = r.start.max(POOL_BASE);
        let e = r.end.min(POOL_BASE + POOL_SIZE);
        if s >= e {
            continue;
        }
        let (s, e) = pages(s - POOL_BASE, e - s);
        // Views of one buffer come in a row.
        match out.last_mut() {
            Some(l) if l.0 <= s && s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
}

impl MemRelease {
    /// H30: stamps the sparse pool's pages that the batch just handed to
    /// Vulkan on queue `q` (0 graphics, 1 compute) may touch, with its last
    /// value `v` (every command of the batch, its prelude included, is done
    /// once `q` reaches `v`): `p`'s copies, zero fills and card reads through
    /// pool offsets (the release prelude, if this batch carries it) and the
    /// title ranges `lists` name (`named`, `named_exact`, `named_weak`: every
    /// list with a segment in the batch). Also stamps the ranges unpinned since the last
    /// take with `sent` (graphics and compute values handed out now). Call
    /// under the submitter's lock, after the batch is handed out and before
    /// any later sparse flush. A no-op with `VICTORY_VK_SPARSE_NARROW_WAIT`
    /// off (every remap then waits for all readers).
    pub fn stamp_given(
        &self,
        q: usize,
        v: u64,
        p: Option<&Prepared>,
        lists: &[&Recorded],
        sent: [u64; 2],
    ) {
        let mut own = p.map(own_spans).unwrap_or_default();
        self.stamp_batch(q, v, &mut own, lists, sent);
    }

    /// [`stamp_given`](Self::stamp_given) with the prelude's part taken before
    /// ([`own_spans`]). `own` is left empty, or with anything.
    pub(crate) fn stamp_batch(
        &self,
        q: usize,
        v: u64,
        own: &mut Spans,
        lists: &[&Recorded],
        sent: [u64; 2],
    ) {
        if !crate::mem::sparse::sparse_narrow_wait_on() {
            return;
        }
        std::thread_local! {
            static NAMES: std::cell::RefCell<Names> = std::cell::RefCell::default();
        }
        NAMES.with_borrow_mut(|names| {
            names.clear();
            if q <= 1 {
                std::mem::swap(&mut names.own, own);
                for l in lists {
                    title_spans(&l.named_weak, &mut names.weak);
                    // A list with a broad name (`mem::sparse::strong`): all its
                    // names as broad, and those that are not as they are.
                    match &l.named_exact {
                        Some(some) => {
                            title_spans(&l.named, &mut names.broad);
                            title_spans(some, &mut names.exact);
                        }
                        None => title_spans(&l.named, &mut names.exact),
                    }
                }
                names.finish();
            }
            let unpinned = self.engine.take_unpinned();
            let mut pool = lock_pool(&self.sparse);
            stamp_unpinned(&mut pool, &unpinned, sent);
            pool.note_handed(sent);
            if q > 1 {
                return;
            }
            pool.stamp_names(q, v, names);
            pool.log_names(q, v, &names.exact);
        });
    }
}
