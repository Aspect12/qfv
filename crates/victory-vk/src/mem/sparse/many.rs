//! A batch's stamps in one walk (`VICTORY_VK_STAMP_MANY`, on; `=0`: a range at
//! a time).
//!
//! A batch names thousands of ranges all over the pool, and each was stamped by
//! itself: a look into the map of frozen pages, then the stamps' chunk, its
//! pointer and its slots, a miss each, in one or two tables. The submitting
//! thread has the pool's lock meanwhile, and the next release waits for the
//! thread. Here the ranges come sorted. The frozen pages are met on the way
//! through them, in order, and what the next ranges will touch is asked for
//! ahead.

use std::sync::OnceLock;

use super::hold::Readers;
use super::{
    BUFFER_SIZE, H30_STAMP_CALLS, H30_STAMP_PAGES, PAGE, STAMP_CHUNK, SparsePool, Stamps, h30_stat,
};

fn many_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::hold::on_unless_off("VICTORY_VK_STAMP_MANY"))
}

/// How a batch names a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NameKind {
    /// [`SparsePool::stamp_weak`].
    Weak,
    /// [`SparsePool::stamp_broad`].
    Broad,
    /// [`SparsePool::stamp`].
    Exact,
}

/// Ranges ahead whose chunk pointers, and whose slots, are asked for.
const AHEAD: [usize; 2] = [12, 6];

/// Asks for the cache line of `t`.
#[inline]
fn prefetch<T>(t: &T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is part of x86-64, and a prefetch faults at no address.
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(t).cast());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = t;
}

impl Stamps {
    /// [`stamp`](Stamps::stamp) for each of `spans` (pool offsets, page
    /// aligned).
    fn stamp_spans(&mut self, spans: &[(u64, u64)], q: usize, v: u64) -> u64 {
        let page = |off: u64| (off / PAGE) as usize;
        let mut ops = 0;
        for (i, &(s, e)) in spans.iter().enumerate() {
            if let Some(&(s, _)) = spans.get(i + AHEAD[0]) {
                let at = page(s) / STAMP_CHUNK;
                if let (Some(all), Some(chunk)) = (self.chunk_all.get(at), self.chunks.get(at)) {
                    prefetch(all);
                    prefetch(chunk);
                }
            }
            if let Some(&(s, _)) = spans.get(i + AHEAD[1])
                && let Some(Some(chunk)) = self.chunks.get(page(s) / STAMP_CHUNK)
            {
                prefetch(&chunk[page(s) % STAMP_CHUNK]);
            }
            ops += self.stamp(page(s), page(e), q, v);
        }
        ops
    }
}

impl SparsePool {
    /// Queue `q`'s batch `v` names `spans` so: pool offsets, page aligned,
    /// sorted and apart.
    pub(crate) fn stamp_spans(&mut self, kind: NameKind, q: usize, v: u64, spans: &[(u64, u64)]) {
        self.stamp_spans_as(many_on(), kind, q, v, spans);
    }

    pub(super) fn stamp_spans_as(
        &mut self,
        many: bool,
        kind: NameKind,
        q: usize,
        v: u64,
        spans: &[(u64, u64)],
    ) {
        if q > 1 || spans.is_empty() {
            return;
        }
        debug_assert!(spans.is_sorted_by(|a, b| a.1 <= b.0));
        debug_assert!(spans.iter().all(|s| (s.0 | s.1) % PAGE == 0 && s.0 < s.1));
        if !many {
            for &(s, e) in spans {
                match kind {
                    NameKind::Weak => self.stamp_weak(q, v, s, e - s),
                    NameKind::Broad => self.stamp_broad(q, v, s, e - s),
                    NameKind::Exact => self.stamp(q, v, s, e - s),
                }
            }
            return;
        }
        debug_assert!(spans.iter().all(|s| s.1 <= BUFFER_SIZE));
        match kind {
            NameKind::Weak => {}
            NameKind::Broad => {
                self.frozen_in(spans, |r| {
                    r.broad[q] = r.broad[q].max(v);
                    if !r.gone {
                        r.all[q] = r.all[q].max(v);
                    }
                });
                if self.hold.broad.chunk_all.is_empty() {
                    self.hold.broad = Stamps::new();
                }
                self.hold.broad.stamp_spans(spans, q, v);
            }
            NameKind::Exact => {
                self.frozen_in(spans, |r| {
                    r.all[q] = r.all[q].max(v);
                    r.exact[q] = r.exact[q].max(v);
                });
                self.exact.stamp_spans(spans, q, v);
            }
        }
        let ops = self.stamps.stamp_spans(spans, q, v);
        h30_stat(H30_STAMP_CALLS, spans.len() as u64);
        h30_stat(H30_STAMP_PAGES, ops);
    }

    /// `f` for each frozen page that starts in one of `spans`.
    fn frozen_in(&mut self, spans: &[(u64, u64)], mut f: impl FnMut(&mut Readers)) {
        let frozen = &mut self.hold.frozen;
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else {
            return;
        };
        if frozen.is_empty() {
            return;
        }
        let mut left = spans.iter().peekable();
        for (&off, r) in frozen.range_mut(first.0..last.1) {
            while left.next_if(|s| s.1 <= off).is_some() {}
            match left.peek() {
                Some(s) if s.0 <= off => f(r),
                Some(_) => {}
                None => return,
            }
        }
    }
}

#[cfg(test)]
#[path = "many_tests.rs"]
mod tests;
