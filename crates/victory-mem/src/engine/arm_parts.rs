//! How an arm's protects are cut into calls of the protector
//! (`VICTORY_VK_ARM_COALESCE`, on; `=0`: 32 re-arms and 8 or 32 new pages a
//! call, in the order they were backed).
//!
//! The protector makes one `VirtualProtect` for pages that follow one another
//! in a view, and each call stops every processor for a moment. The new pages
//! came to it 8 at a time, unsorted: a burst of 512 that the title mapped as
//! one view took 64 calls. Here they are sorted, and a part ends where a run of
//! pages does, or at [`p99::ARM_RUN_MAX`].
//!
//! **Not every run is a view.** The title's scatter maps, and the page mappings
//! of the card's queues, make a view a page, and a `VirtualProtect` cannot span
//! two. There a long part saves nothing, and whoever waits for one of its pages
//! (with the pages' protect shards held) waits for up to 64 calls. So
//! [`RunCost`] keeps how many calls the last runs took, and while that is more
//! than one for every two pages a part is no longer than it was before.
//!
//! **Why the views stay a page each** (4.9 pages a call in a drive, run 2903).
//! `XMemMapPhysicalPages` makes one view of a run of pages already. The scatter
//! form and the card's page mappings could map a run as one only if its
//! placeholders were joined first (`MEM_COALESCE_PLACEHOLDERS`), and the title
//! changes such pages one by one later: each change would then unmap the whole
//! view and map the rest again, with every page of it gone for a moment and its
//! guards to set anew. The calls are made ahead of the release instead
//! ([`prearm`](super::prearm)). Nor can a view be mapped read-only at once: it
//! could never be made writable after.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{ArmOps, Engine, p99};
use crate::PhysPage;
use crate::guard::GuardOp;

/// Pages of a run from which its cost is counted.
const COUNTED: usize = 4;

/// What the protects of the last runs of new pages cost: pages in the high
/// half, OS calls in the low one, older ones for less and less. (Only a hint: a
/// lost update does no harm.)
#[derive(Default)]
pub(super) struct RunCost(AtomicU64);

impl RunCost {
    fn note(&self, pages: usize, calls: u64) {
        let v = self.0.load(Relaxed);
        let fade = |n: u64| n - n.div_ceil(8);
        let pages = fade(v >> 32) + pages as u64 * 16;
        let calls = fade(v & 0xffff_ffff) + calls.min(1 << 16) * 16;
        self.0.store(pages << 32 | calls, Relaxed);
    }

    /// Runs are cheaper than their pages one by one.
    pub(super) fn joins(&self) -> bool {
        let v = self.0.load(Relaxed);
        2 * (v & 0xffff_ffff) <= v >> 32
    }
}

pub(super) fn follows(a: PhysPage, b: PhysPage) -> bool {
    a.section == b.section && a.page.checked_add(1) == Some(b.page)
}

/// Whether the protector can make one call of the end of `a` and the start of
/// `b`.
fn op_follows(a: &GuardOp, b: &GuardOp) -> bool {
    follows(a.page, b.page) && a.to == b.to && a.units & 1 << 15 != 0 && b.units & 1 != 0
}

/// Cuts `v` into parts of `least`, each a run longer if a run goes on there,
/// up to `most`. The end of each part.
pub(super) fn cut<T>(
    v: &[T],
    least: usize,
    most: usize,
    follows: impl Fn(&T, &T) -> bool,
) -> Vec<usize> {
    let mut ends = Vec::with_capacity(v.len().div_ceil(least));
    let mut at = 0;
    while at < v.len() {
        let mut end = (at + least).min(v.len());
        while end < v.len() && end - at < most && follows(&v[end - 1], &v[end]) {
            end += 1;
        }
        ends.push(end);
        at = end;
    }
    ends
}

/// The parts that end at `ends`.
pub(super) fn ranges(ends: &[usize]) -> impl Iterator<Item = Range<usize>> + '_ {
    let from = std::iter::once(0).chain(ends.iter().copied());
    from.zip(ends).map(|(a, &b)| a..b)
}

impl Engine {
    /// The parts of `ops` for [`arm_protect_part`](Engine::arm_protect_part):
    /// the end of each part of [`ArmOps::ops`], then of [`ArmOps::fresh`].
    /// `shared`: several threads take them, and wait for them.
    pub fn arm_parts(&self, ops: &ArmOps, shared: bool) -> [Vec<usize>; 2] {
        // Asynchronous arms call the protector for a few pages at a time; else
        // the re-arms are one call.
        let rearms = if p99::arm_fresh_async_on() {
            p99::ARM_CHUNK
        } else {
            ops.ops.len().max(1)
        };
        let fresh = if shared {
            p99::ARM_CHUNK_SHARED
        } else {
            p99::ARM_CHUNK
        };
        let joins = ops.joined && self.run_cost.joins();
        let most = |least: usize| {
            if joins {
                p99::ARM_RUN_MAX.max(least)
            } else {
                least
            }
        };
        [
            cut(&ops.ops, rearms, most(rearms), op_follows),
            cut(&ops.fresh, fresh, most(fresh), |a, b| follows(*a, *b)),
        ]
    }

    /// The protects of the new pages `some` took `calls` OS calls.
    pub(super) fn note_run_cost(&self, some: &[PhysPage], calls: u64) {
        if some.len() >= COUNTED && some.windows(2).all(|w| follows(w[0], w[1])) {
            self.run_cost.note(some.len(), calls);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SectionId;
    use crate::guard::Protect;

    fn pages(of: &[(u32, Range<u32>)]) -> Vec<PhysPage> {
        (of.iter())
            .flat_map(|(s, r)| {
                r.clone().map(|page| PhysPage {
                    section: SectionId(*s),
                    page,
                })
            })
            .collect()
    }

    /// The parts cover all, in order; a run stays whole up to the limit, and
    /// scattered pages come no more than `least` at a time.
    #[test]
    fn p99_parts_end_where_runs_do() {
        let cuts = |v: &[PhysPage], most| cut(v, 8, most, |a, b| follows(*a, *b));
        assert_eq!(cuts(&[], 64), []);
        assert_eq!(cuts(&pages(&[(1, 0..200)]), 64), [64, 128, 192, 200]);
        assert_eq!(cuts(&pages(&[(1, 0..20)]), 8), [8, 16, 20]);
        // Another section's pages do not follow, nor do these past a gap.
        assert_eq!(cuts(&pages(&[(1, 0..12), (2, 12..30)]), 64), [12, 30]);
        assert_eq!(cuts(&pages(&[(1, 0..10), (1, 11..30)]), 64), [10, 29]);
        let apart: Vec<_> = (0..20).map(|k| (1, 2 * k..2 * k + 1)).collect();
        assert_eq!(cuts(&pages(&apart), 64), [8, 16, 20]);
        let all: Vec<_> = ranges(&[8, 16, 20]).collect();
        assert_eq!(all, [0..8, 8..16, 16..20]);
    }

    #[test]
    fn p99_rearms_follow_only_if_one_call_can_cover_them() {
        let op = |page, units, to| GuardOp {
            page: PhysPage {
                section: SectionId(1),
                page,
            },
            units,
            to,
        };
        let w = Protect::WriteGuard;
        assert!(op_follows(&op(1, 0x8000, w), &op(2, 1, w)));
        assert!(!op_follows(&op(1, 0x4000, w), &op(2, 1, w)));
        assert!(!op_follows(&op(1, 0x8000, w), &op(2, 2, w)));
        assert!(!op_follows(&op(1, 0xffff, w), &op(3, 0xffff, w)));
        assert!(!op_follows(&op(1, 0xffff, w), &op(2, 1, Protect::Open)));
    }

    /// Long parts while a run is a call or two (two views of it), short ones once
    /// each page is a view, and long ones again.
    #[test]
    fn p99_the_cost_of_runs_says_whether_they_join() {
        let c = RunCost::default();
        assert!(c.joins(), "nothing known");
        c.note(8, 2);
        assert!(c.joins());
        for _ in 0..20 {
            c.note(8, 8);
        }
        assert!(!c.joins());
        for _ in 0..20 {
            c.note(8, 1);
        }
        assert!(c.joins());
        for _ in 0..1000 {
            c.note(64, u64::MAX);
        }
        assert!(!c.joins(), "no overflow into the pages");
    }
}
