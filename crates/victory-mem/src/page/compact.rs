//! Live pages moved out of the pool's thin blocks, so that these empty.
//!
//! A 4 MiB block of the sparse pool goes back to the driver once none of its
//! 64 backings is in use. [`shrink`](super::shrink) takes the cold pages out;
//! one page that a descriptor pins, or that every frame names, then keeps the
//! block. Here such a page gets a backing in a fuller block.
//!
//! The page table's part of a move: every address of the page is bound to the
//! new backing, and the old one to a *parking page* (past the window, where no
//! title address leads), all in one batch of binds. The backend copies the
//! bytes from one to the other on the card before anything reads them. When
//! that copy is done, [`PageTable::end_move`] takes the parking page back and
//! the old backing is free.
//!
//! The bytes stay the card's own, so nothing is read from title memory, and no
//! guard, owner, pin or name changes: to all of these the page is where it was.

use super::{Inner, PageTable, VaSet, Walk, check_backing};
use crate::PhysPage;
use crate::page::Backing;

/// What [`PageTable::compact_plan`] may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactRule {
    /// Backings a block holds.
    pub per_block: u32,
    /// Free backings in the pool, and how many of them must stay.
    pub free: usize,
    pub spare: usize,
    /// Blocks with more pages than this are not worth their copies.
    pub fullest: u32,
    /// Most blocks to empty.
    pub blocks: usize,
}

/// The blocks to empty, and the pages in them, block by block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompactPlan {
    pub blocks: Vec<u32>,
    pub pages: Vec<PhysPage>,
}

impl PageTable {
    /// The blocks with the fewest pages, as many as the free backings of the
    /// others have room for. A block with a page of the card's (`card`) is
    /// left alone: a copy-back may be on its way to it. `card` runs under the
    /// table's lock and must take none. By [`Walk::Pieces`] the plan may be out
    /// of date at once: each page is checked again when it moves
    /// ([`move_backings`](Self::move_backings)).
    pub fn compact_plan(
        &self,
        rule: CompactRule,
        card: impl Fn(&PhysPage) -> bool,
        walk: Walk,
    ) -> CompactPlan {
        let most = (rule.free.saturating_sub(rule.spare) / rule.per_block.max(1) as usize)
            .min(rule.blocks);
        if most == 0 {
            return CompactPlan::default();
        }
        // (pages, has one of the card's) by block, and where each page is.
        let mut blocks: Vec<(u32, bool)> = Vec::new();
        let mut backed: Vec<(u32, PhysPage)> = Vec::new();
        self.visit_backed(walk, |_, phys, info| {
            let at = info.backing.block as usize;
            if at >= blocks.len() {
                blocks.resize(at + 1, (0, false));
            }
            blocks[at].0 += 1;
            blocks[at].1 |= card(phys);
            backed.push((at as u32, *phys));
        });
        let mut thin: Vec<(u32, u32)> = blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.0 > 0 && b.0 <= rule.fullest && !b.1)
            .map(|(at, b)| (b.0, at as u32))
            .collect();
        thin.sort_unstable();
        // Holes in the blocks that stay: a block taken moves its pages into
        // them, and its own holes are none any more.
        let hole = |pages: u32| u64::from(rule.per_block.saturating_sub(pages));
        let mut room: u64 = blocks.iter().filter(|b| b.0 > 0).map(|b| hole(b.0)).sum();
        let mut plan = CompactPlan::default();
        for &(pages, at) in thin.iter().take(most) {
            let left = room.saturating_sub(hole(pages));
            if left < u64::from(pages) {
                break;
            }
            room = left - u64::from(pages);
            plan.blocks.push(at);
        }
        if plan.blocks.is_empty() {
            return plan;
        }
        let mut turn = vec![u32::MAX; blocks.len()];
        for (i, &at) in plan.blocks.iter().enumerate() {
            turn[at as usize] = i as u32;
        }
        let mut pages: Vec<(u32, PhysPage)> = (backed.into_iter())
            .map(|(at, phys)| (turn[at as usize], phys))
            .filter(|p| p.0 != u32::MAX)
            .collect();
        pages.sort_unstable();
        plan.pages = pages.into_iter().map(|p| p.1).collect();
        plan
    }

    /// Moves each page to a new backing: `(page, from, to)`, `from` being
    /// where it is now. Queues the binds. False for a page that is left as it
    /// was: it has another backing by now, no address, or no parking page is
    /// free. The caller copies `from` to `to` in the submission that sends the
    /// binds, ahead of everything that may read the page, and calls
    /// [`end_move`](Self::end_move) once that copy is done.
    pub fn move_backings(&self, moves: &[(PhysPage, Backing, Backing)]) -> Vec<bool> {
        let mut inner = self.lock();
        let done = moves
            .iter()
            .map(|&(phys, from, to)| inner.move_backing(phys, from, to))
            .collect();
        self.note_parked(&inner);
        done
    }

    /// The copy out of `from` is done: its parking page is bound to zero
    /// (queued) and goes back. `from` is free once that bind has landed.
    pub fn end_move(&self, from: &[Backing]) {
        let mut inner = self.lock();
        for &b in from {
            debug_assert!(inner.rev.page(b).is_none(), "{b:?} is in use");
            inner.unpark(b);
        }
        self.note_parked(&inner);
    }
}

impl Inner {
    fn move_backing(&mut self, phys: PhysPage, from: Backing, to: Backing) -> bool {
        check_backing(to);
        let Some(info) = self.backed.get(&phys) else {
            return false;
        };
        if info.backing != from || from == to || self.parked.contains_key(&from) {
            return false;
        }
        debug_assert!(self.rev.page(to).is_none(), "{to:?} is in use");
        let Some(mut vas) = self.rev.vas(from).map(VaSet::to_vec) else {
            return false;
        };
        // The parking page first: `from` is never without an address.
        if !self.park(from) {
            return false;
        }
        if let Some(info) = self.backed.get_mut(&phys) {
            info.backing = to;
        }
        self.last_named.moved(from, to);
        self.rev.edit(from, |s| s.page = None);
        self.rev.edit(to, |s| s.page = Some(phys));
        vas.sort_unstable();
        for va in vas {
            self.bind(va, Some(to));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::Bind;
    use crate::{PAGE, Range, SectionId};

    const A: u64 = 1 << 34;
    const RULE: CompactRule = CompactRule {
        per_block: 4,
        free: 100,
        spare: 0,
        fullest: 3,
        blocks: 100,
    };

    fn p(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    fn at(block: u32, page: u32) -> Backing {
        Backing { block, page }
    }

    /// Pages `0..n`, four to a block.
    fn table(n: u32) -> PageTable {
        let t = PageTable::new(Range::new(A, 1 << 30));
        for i in 0..n {
            t.map(A + u64::from(i) * PAGE, p(i));
            assert!(t.set_backing(p(i), at(i / 4, i % 4)));
        }
        t.take_binds();
        t
    }

    #[test]
    fn a_plan_empties_the_thinnest_blocks_that_the_others_have_room_for() {
        let t = table(20);
        // Pages in use by block: 1, 2, 2, 3, 4.
        t.clear_backing(&[1, 2, 3, 6, 7, 10, 11, 15].map(p));
        let plan = |rule, card: Option<PhysPage>| {
            let got = t.compact_plan(rule, |ph| Some(*ph) == card, Walk::Whole);
            // The same, a piece at a time.
            let pieces = t.compact_plan(rule, |ph| Some(*ph) == card, Walk::Pieces);
            assert_eq!(got, pieces);
            (got.blocks, got.pages)
        };
        // Block 0's page and block 1's two go; block 2's would need two holes
        // and one is left.
        assert_eq!(plan(RULE, None), (vec![0, 1], [0, 4, 5].map(p).to_vec()));
        // Not a block with a page of the card's.
        assert_eq!(plan(RULE, Some(p(0))).0, [1, 2]);
        // The free backings that must stay, the most blocks, the fullest.
        let r = |free, spare| CompactRule {
            free,
            spare,
            ..RULE
        };
        assert_eq!(plan(r(8, 4), None).0, [0]);
        assert_eq!(plan(r(8, 5), None).0, [] as [u32; 0]);
        assert_eq!(plan(CompactRule { blocks: 1, ..RULE }, None).0, [0]);
        let thin = CompactRule { fullest: 1, ..RULE };
        assert_eq!(plan(thin, None).0, [0]);
    }

    #[test]
    fn a_move_binds_every_address_to_the_new_backing_and_parks_the_old_one() {
        let t = table(4);
        // Page 1 shows at a second address, is pinned there, and is named.
        let second = A + 9 * PAGE;
        t.map(second, p(1));
        t.pin(Range::new(second, 4));
        t.take_newly_named(7);
        t.take_binds();
        let (from, to) = (at(0, 1), at(5, 0));
        assert_eq!(t.move_backings(&[(p(1), from, to)]), [true]);
        assert_eq!(t.backing(p(1)), Some(to));
        let park = t.parking().start;
        let b = |va, to| Bind { va, to };
        assert_eq!(
            t.take_binds(),
            [
                b(park, Some(from)),
                b(A + PAGE, Some(to)),
                b(second, Some(to))
            ]
        );
        assert!(t.pinned(second), "a pin is the address's");
        assert!(t.orphans().is_empty());
        assert!(t.parked_pages().is_empty(), "no page to be given back");
        // Its age is what it was.
        assert_eq!(t.still_cold(&[p(1)], 100, 90), []);
        // The copy is done.
        t.end_move(&[from]);
        assert_eq!(t.take_binds(), [b(park, None)]);
        assert!(!t.parked_any());
        // The page goes as any other does.
        t.unpin(Range::new(second, 4));
        assert_eq!(t.clear_backing(&[p(1)]), [(p(1), to)]);
        assert_eq!(t.take_binds().len(), 2);
    }

    #[test]
    fn a_page_that_is_not_where_the_plan_saw_it_stays() {
        let t = table(4);
        t.clear_backing(&[p(2)]);
        // Page 3 lost its address: it is parked, and about to be given back.
        t.map(A + 3 * PAGE, p(8));
        t.take_binds();
        let moves = [
            (p(0), at(0, 3), at(5, 0)),
            (p(2), at(0, 2), at(5, 1)),
            (p(3), at(0, 3), at(5, 2)),
            (p(0), at(0, 0), at(0, 0)),
        ];
        assert_eq!(t.move_backings(&moves), [false; 4]);
        assert_eq!(t.take_binds(), []);
        assert_eq!(t.backing(p(0)), Some(at(0, 0)));
    }

    /// The title takes the page's address, or its section, while the copy
    /// runs: the new backing is what goes, the old one stays parked.
    #[test]
    fn a_page_that_goes_while_it_moves_takes_only_its_new_backing_along() {
        for drop_section in [false, true] {
            let t = table(1);
            let (from, to) = (at(0, 0), at(5, 0));
            assert_eq!(t.move_backings(&[(p(0), from, to)]), [true]);
            t.take_binds();
            let gone = if drop_section {
                t.drop_section(SectionId(1))
            } else {
                t.clear_backing(&[p(0)])
            };
            assert_eq!(gone, [(p(0), to)]);
            assert!(t.parked_any());
            t.end_move(&[from]);
            assert!(!t.parked_any());
        }
    }
}
