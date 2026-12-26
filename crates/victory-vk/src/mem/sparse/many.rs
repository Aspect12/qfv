//! A batch's stamps in one walk (`VICTORY_VK_STAMP_MANY`, on; `=0`: a range at
//! a time).
//!
//! A batch names thousands of ranges all over the pool, and each was stamped by
//! itself: a look into the map of frozen pages, then the stamps' chunk, its
//! pointer and its slots, a miss each, in one or two tables. The submitting
//! thread has the pool's lock meanwhile, and the next release waits for the
//! thread. Here the ranges come sorted, and what the next ones will touch is
//! asked for ahead.
//!
//! The first form of this (run 2900) held the pool's lock three times as long
//! as a range at a time had: it walked every frozen page of the pool twice a
//! batch ([`Frozen`](super::hold::Frozen) has bits for that now), and went
//! through the exact names' stamps once as weak, once as broad and once as exact
//! ones. [`Names`] is made without the lock, and has every page once a table.

use std::sync::OnceLock;

use super::{
    BUFFER_SIZE, H30_STAMP_CALLS, H30_STAMP_PAGES, PAGE, STAMP_CHUNK, SparsePool, Stamps, h30_stat,
};

fn many_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::hold::on_unless_off("VICTORY_VK_STAMP_MANY"))
}

/// Pool offsets of whole pages, sorted and apart.
pub(crate) type Spans = Vec<(u64, u64)>;

/// Sorts `spans` and joins those that touch.
pub(crate) fn join(spans: &mut Spans) {
    // (Stable: rows of sorted ones, end to end, are merged and not sorted anew.)
    spans.sort();
    spans.dedup_by(|b, a| {
        let joins = b.0 <= a.1;
        if joins {
            a.1 = a.1.max(b.1);
        }
        joins
    });
}

/// What one batch touches, by how it is named.
#[derive(Default)]
pub(crate) struct Names {
    /// The batch's own copies.
    pub(crate) own: Spans,
    /// [`SparsePool::stamp_weak`].
    pub(crate) weak: Spans,
    /// [`SparsePool::stamp_broad`].
    pub(crate) broad: Spans,
    /// [`SparsePool::stamp`].
    pub(crate) exact: Spans,
    /// All of them.
    every: Spans,
}

impl Names {
    pub(crate) fn clear(&mut self) {
        let Names {
            own,
            weak,
            broad,
            exact,
            every,
        } = self;
        for spans in [own, weak, broad, exact, every] {
            spans.clear();
        }
    }

    /// The spans are in, in any order.
    pub(crate) fn finish(&mut self) {
        for spans in [&mut self.weak, &mut self.broad, &mut self.exact] {
            join(spans);
        }
        debug_assert!(self.own.is_sorted_by(|a, b| a.1 <= b.0));
        // A broad list's names have its exact ones among them. A page's exact
        // stamp says more than the broad one, so those are left out here (whole
        // ones only: a hole in a wide range costs more than it saves).
        let mut i = 0;
        let exact = &self.exact;
        self.broad.retain(|b| {
            while exact.get(i).is_some_and(|e| e.1 < b.1) {
                i += 1;
            }
            exact.get(i).is_none_or(|e| b.0 < e.0)
        });
        self.every.clear();
        for spans in [&self.weak, &self.broad, &self.exact, &self.own] {
            self.every.extend_from_slice(spans);
        }
        join(&mut self.every);
    }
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
    /// Queue `q`'s batch `v` touches `names` ([`Names::finish`]ed).
    pub(crate) fn stamp_names(&mut self, q: usize, v: u64, names: &Names) {
        self.stamp_names_as(many_on(), q, v, names);
    }

    pub(super) fn stamp_names_as(&mut self, many: bool, q: usize, v: u64, names: &Names) {
        if q > 1 {
            return;
        }
        if !many {
            for &(s, e) in &names.own {
                self.stamp(q, v, s, e - s);
            }
            for &(s, e) in &names.weak {
                self.stamp_weak(q, v, s, e - s);
            }
            for &(s, e) in &names.broad {
                self.stamp_broad(q, v, s, e - s);
            }
            for &(s, e) in &names.exact {
                self.stamp(q, v, s, e - s);
            }
            return;
        }
        debug_assert!(names.every.iter().all(|s| s.1 <= BUFFER_SIZE));
        let frozen = &mut self.hold.frozen;
        if !names.broad.is_empty() {
            for &(s, e) in &names.broad {
                frozen.each_in(s, e, |r| {
                    r.broad[q] = r.broad[q].max(v);
                    if !r.gone {
                        r.all[q] = r.all[q].max(v);
                    }
                });
            }
            if self.hold.broad.chunk_all.is_empty() {
                self.hold.broad = Stamps::new();
            }
            self.hold.broad.stamp_spans(&names.broad, q, v);
        }
        for spans in [&names.own, &names.exact] {
            for &(s, e) in spans {
                frozen.each_in(s, e, |r| {
                    r.all[q] = r.all[q].max(v);
                    r.exact[q] = r.exact[q].max(v);
                });
            }
            self.exact.stamp_spans(spans, q, v);
        }
        let ops = self.stamps.stamp_spans(&names.every, q, v);
        h30_stat(H30_STAMP_CALLS, names.every.len() as u64);
        h30_stat(H30_STAMP_PAGES, ops);
    }
}

#[cfg(test)]
#[path = "many_tests.rs"]
mod tests;
