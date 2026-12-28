//! `VICTORY_VK_SPARSE_RECLAIM_EXTENTS` (on; `=0` off): the pages that the reclaim
//! freed go to new pages by rows of addresses.
//!
//! **Why.** A run of a bind ends where the title addresses stop following each
//! other *or* where the backings do. [`extents`](super::extents) looked at the
//! backings alone: it laid the pages over the longest free stretches one after
//! the other, so a stretch ended in the middle of a row of addresses and the
//! next row began in the middle of a stretch. With rows and stretches of a few
//! pages each, as in a worn pool, nearly every end of either cost a run: binds of
//! 2,630 pages had 1,551 runs (run 3025).
//!
//! **What.** The pages come as rows ([`of`]: pages next to each other at a title
//! address). Each row, the longest first, gets the shortest stretch that holds
//! it, and is cut only if none does. Small releases do the same: they fill the
//! small holes and leave the long stretches to those that need them. (They took
//! the lowest free pages of the fullest block, whatever they cut up there.) Among
//! stretches of one length the fullest block's goes first.
//!
//! As many blocks are made as were before: those that the free pages fall short
//! by. They are made first, so that the longest rows go there. So the pool's peak
//! is the same (`vk_cpu_w17b_same_drive_blocks_bench`); between peaks it is up
//! to 5 % larger there, since its blocks empty a little later.
//!
//! **Not done: a reclaim that picks its pages for long stretches.** It was tried
//! in the model of `vk_cpu_w17b_worn_pool_bench` and is not in the code. It had
//! to pass over the oldest pages, and more of those it took came back: 5 to 33 %
//! more pages were backed, bound and filled. A burst of short rows had hardly
//! fewer runs for it, as the rows end the runs there.

use victory_mem::{PAGE, PageTable, PhysPage};

use super::extents::{self, Extent};

/// The switch. Not over the budget, where blocks must empty.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        super::hold::on_unless_off("VICTORY_VK_SPARSE_RECLAIM_EXTENTS") && super::sparse_contig_on()
    }) && crate::mem::vram_pressure() < crate::mem::VramPressure::Over
}

/// The lengths of the rows that `pages` (in the order of their addresses) make:
/// a page is in the row of the one before it if it follows it at any address.
pub(crate) fn of(table: &PageTable, pages: &[PhysPage]) -> Vec<u32> {
    if pages.len() < 2 {
        return vec![1; pages.len()];
    }
    let (mut backed, mut vas, mut ends) = (Vec::new(), Vec::new(), Vec::new());
    let all = vec![true; pages.len()];
    table.backed_and_aliases_flat(pages, &all, &mut backed, &mut vas, &mut ends);
    let mut rows = Vec::new();
    let mut last: &[u64] = &[];
    let mut from = 0;
    for &end in &ends {
        let at = &vas[from..end as usize];
        from = end as usize;
        // (Both ascending; nearly always one address each.)
        let follows = last
            .iter()
            .any(|&va| at.binary_search(&(va + PAGE)).is_ok());
        match rows.last_mut() {
            Some(n) if follows => *n += 1,
            _ => rows.push(1),
        }
        last = at;
    }
    rows
}

/// From this many rows on the stretches of a length are sorted once, not looked
/// through for each row.
const SORT: usize = 32;

/// Stretches by length.
struct Stock<'a> {
    free: &'a [Vec<u32>],
    by_len: Vec<Vec<Extent>>,
    /// No stretch is longer.
    most: usize,
    /// Those of a length are in order, the next to take last.
    sorted: bool,
}

/// The least goes first: of the fullest block.
fn order(free: &[Vec<u32>], e: &Extent) -> (usize, u32, u32) {
    (free[e.block as usize].len(), e.block, e.start)
}

impl Stock<'_> {
    fn new(free: &[Vec<u32>], sorted: bool) -> Stock<'_> {
        let all = extents::all(free);
        let most = all.iter().map(|e| e.len).max().unwrap_or(0) as usize;
        let mut by_len = vec![Vec::new(); most + 1];
        for e in all {
            by_len[e.len as usize].push(e);
        }
        if sorted {
            for v in &mut by_len {
                v.sort_unstable_by_key(|e| std::cmp::Reverse(order(free, e)));
            }
        }
        Stock {
            free,
            by_len,
            most,
            sorted,
        }
    }

    /// `n` pages in a row from the shortest stretch that holds them, else the
    /// longest there is.
    fn take(&mut self, n: u32) -> Option<Extent> {
        while self.most > 0 && self.by_len[self.most].is_empty() {
            self.most -= 1;
        }
        let from = (n as usize).min(self.most);
        if from == 0 {
            return None;
        }
        let of = self.by_len[from..=self.most]
            .iter_mut()
            .find(|v| !v.is_empty())?;
        let mut e = if self.sorted {
            of.pop()?
        } else {
            let at = (0..of.len()).min_by_key(|&i| order(self.free, &of[i]))?;
            of.swap_remove(at)
        };
        if e.len > n {
            let rest = Extent {
                start: e.start + n,
                len: e.len - n,
                ..e
            };
            self.by_len[rest.len as usize].push(rest);
            e.len = n;
        }
        Some(e)
    }
}

/// The stretches for `rows`, in the order of their pages. `free` (each block's
/// free pages, in descending order) holds at least as many.
pub(super) fn plan(free: &[Vec<u32>], rows: &[u32]) -> Vec<Extent> {
    let mut stock = Stock::new(free, rows.len() >= SORT);
    // What is left to place: by length, the page it begins at.
    let most = rows.iter().copied().max().unwrap_or(0) as usize;
    let mut left: Vec<Vec<u32>> = vec![Vec::new(); most + 1];
    let mut at = 0;
    for &n in rows {
        left[n as usize].push(at);
        at += n;
    }
    let mut out: Vec<(u32, Extent)> = Vec::with_capacity(rows.len());
    for n in (1..=most).rev() {
        while let Some(at) = left[n].pop() {
            let Some(e) = stock.take(n as u32) else {
                debug_assert!(false, "fewer free pages than asked for");
                break;
            };
            if (e.len as usize) < n {
                left[n - e.len as usize].push(at + e.len);
            }
            out.push((at, e));
        }
    }
    out.sort_unstable_by_key(|p| p.0);
    out.into_iter().map(|p| p.1).collect()
}

#[cfg(test)]
#[path = "rows_tests.rs"]
mod tests;
