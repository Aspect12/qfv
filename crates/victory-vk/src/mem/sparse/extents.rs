//! `VICTORY_VK_SPARSE_EXTENTS` (on; `=0` off): the backings of a release that
//! backs many pages come from the longest stretches of free pages.
//!
//! **Why.** A bind costs WDDM about 0.01 ms a run on top of some 2.3 ms (runs
//! 2885 and 2886), and nothing on the card runs beside it when the frame's first
//! batch waits for it. [`SparsePool::back`](super::SparsePool::back) took the
//! free pages of the busiest block first, so that blocks empty. In a worn pool
//! those are single holes: a burst of 2,000 new pages, which the title maps in a
//! row, became nearly as many runs. In run 3022 such binds took 15 to 23 ms with
//! no wait of their own, nothing ahead of them on their queue and an idle card.
//!
//! **What.** The pages to back come in the order of their addresses
//! (`victory_mem::PageTable::take_newly_named`), so backings in a row make one
//! run. From [`MIN`] pages on they are taken from the longest stretches, and the
//! last of them from the shortest one that holds the rest. Fewer pages fill the
//! holes, as before.
//!
//! No block is made that would not have been: only which free pages go differs.
//! A release's pages go by [`rows`](super::rows) now; this is what is left with
//! `VICTORY_VK_SPARSE_RECLAIM_EXTENTS=0`.
//!
//! Over the budget, where every empty block goes back to the driver, the holes
//! are filled first whatever the size.

use std::cmp::Reverse;
use std::sync::OnceLock;

/// The fewest pages worth a look at every stretch.
pub(super) const MIN: usize = 32;

/// Pages `start..start + len` of a block, all free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Extent {
    pub block: u32,
    pub start: u32,
    pub len: u32,
}

/// Whether `n` pages are taken this way.
pub(super) fn wanted(n: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    n >= MIN
        && *ON.get_or_init(|| {
            super::hold::on_unless_off("VICTORY_VK_SPARSE_EXTENTS") && super::sparse_contig_on()
        })
        && crate::mem::vram_pressure() < crate::mem::VramPressure::Over
}

/// Every stretch, by block and page. `free`: each block's free pages, in
/// descending order.
pub(super) fn all(free: &[Vec<u32>]) -> Vec<Extent> {
    let mut all: Vec<Extent> = Vec::new();
    for (block, pages) in free.iter().enumerate() {
        let mut last: Option<Extent> = None;
        for &p in pages.iter().rev() {
            match &mut last {
                Some(e) if e.start + e.len == p => e.len += 1,
                _ => {
                    all.extend(last.take());
                    last = Some(Extent {
                        block: block as u32,
                        start: p,
                        len: 1,
                    });
                }
            }
        }
        all.extend(last);
    }
    all
}

/// The stretches to take `n` pages from (all there are, if they hold fewer).
pub(super) fn plan(free: &[Vec<u32>], n: usize) -> Vec<Extent> {
    let mut all = all(free);
    // The longest last; of the same length, that of the busiest block.
    all.sort_unstable_by_key(|e| {
        let left = free[e.block as usize].len();
        (e.len, Reverse(left), Reverse((e.block, e.start)))
    });
    let mut out = Vec::new();
    let mut rest = n as u32;
    while rest > 0
        && let Some(&longest) = all.last()
    {
        if longest.len < rest {
            all.pop();
            rest -= longest.len;
            out.push(longest);
            continue;
        }
        let len = all[all.partition_point(|e| e.len < rest)].len;
        let e = all[all.partition_point(|e| e.len <= len) - 1];
        out.push(Extent { len: rest, ..e });
        rest = 0;
    }
    out
}

/// Takes `plan`'s pages out of `free`.
pub(super) fn take(free: &mut [Vec<u32>], plan: &[Extent]) {
    for e in plan {
        let v = &mut free[e.block as usize];
        // (Descending, and whole: one stretch of the list.)
        let at = v.partition_point(|&p| p >= e.start + e.len);
        v.drain(at..at + e.len as usize);
    }
}

#[cfg(test)]
#[path = "extents_tests.rs"]
mod tests;
