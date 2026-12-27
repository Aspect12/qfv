//! Pages write-guarded before the card has them
//! (`VICTORY_VK_PREARM_DSTORAGE`, on; `=0` off).
//!
//! **Why.** Backing a page guards it at every title view, a `VirtualProtect`
//! a view and run, and the release's copy of the page waits for that. In a
//! drive that wait is nearly all of `fill` (runs 2903 and 2904), 1.7 ms of a
//! frame of 40 ms or more. Most of those pages were filled by DirectStorage a
//! while before, through a view of our own. So its worker sets the guards once
//! the bytes are there ([`Engine::prearm`]), and the arm finds them set: xmem's
//! shadow leaves the call out.
//!
//! **What a page is meanwhile.** Nothing in the guard table: read-only at its
//! views, noted in their shadows, and nobody's to record. The rules:
//! - **Only a page nobody guards** ([`GuardTable::unguarded_many`]): the
//!   table's word stands for every other, and is not changed here. It is asked
//!   under the page's protect shard, which the arm, a claim and a fault take
//!   too.
//! - **A title store** faults, the table does not know the page, and xmem's
//!   handler opens the whole view of it by its shadow, under the same shard. An
//!   arm after that finds the shadow open and guards it; an arm before it has
//!   the page in the table, and the store faults again into it.
//! - **A kernel write** (`ReadFile`) does not fault, it fails. So
//!   [`Engine::kernel_will_write`] opens these pages too, and holds them
//!   ([`KernelHolds`]): none is guarded early until the write has ended. It
//!   takes the pages from the protector's own views
//!   ([`Protector::pages_shown`]), since some lie outside the page table's
//!   window.
//!
//! [`GuardTable::unguarded_many`]: crate::guard::GuardTable::unguarded_many

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::{Engine, ProtectAs, Protector, Vp, arm_parts, locked, os_protects_now, p99};
use crate::fxhash::FxHashMap;
use crate::guard::{GuardOp, Protect};
use crate::{PhysPage, Range};

/// `VICTORY_VK_PREARM_DSTORAGE` (default on).
pub fn prearm_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_PREARM_DSTORAGE").map_or(true, |v| v.trim() != "0")
    })
}

/// Who asks for an early guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Early {
    /// DirectStorage has written the pages.
    Written,
    /// Pages guarded early show at a new view too.
    NewView,
}

/// The counts of [`take_prearm_counts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrearmCounts {
    /// Pages guarded early after a write.
    pub pages: u64,
    /// Pages guarded early at a new view.
    pub new_view: u64,
    /// OS calls that took.
    pub os: u64,
    /// Views that were read-only already.
    pub skipped: u64,
    /// Pages left alone: guarded or watched in the table (the arm's, a
    /// texture's), shown nowhere, or under a kernel write.
    pub left: u64,
    /// Pages left alone because the title wrote them after the last time.
    pub cooled: u64,
    /// Title stores that faulted on such a page before the card had it.
    pub unbacked_faults: u64,
    /// OS calls that opened such pages for a kernel write.
    pub kernel_opened: u64,
}

static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn count(slot: usize, n: u64) {
    if n != 0 {
        COUNTS[slot].fetch_add(n, Relaxed);
    }
}

/// The counts since the last call, reset.
pub fn take_prearm_counts() -> PrearmCounts {
    let [
        pages,
        new_view,
        os,
        skipped,
        left,
        cooled,
        unbacked_faults,
        kernel_opened,
    ] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    PrearmCounts {
        pages,
        new_view,
        os,
        skipped,
        left,
        cooled,
        unbacked_faults,
        kernel_opened,
    }
}

/// The protector opened a page guarded early for a title store.
pub fn note_unbacked_fault() {
    count(6, 1);
}

/// What [`Protector::prearm`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Prearmed {
    /// Pages guarded at every view now.
    pub pages: u64,
    /// Of their views, those that were already.
    pub skipped: u64,
    /// Pages left open because the title wrote them after the last time.
    pub cooled: u64,
}

/// The pages under kernel writes that have not ended, with how many. A leaf
/// lock; changed for a write's start under the pages' protect shards.
pub(super) type KernelHolds = Mutex<FxHashMap<PhysPage, u32>>;

impl Engine {
    /// Write-guards those of `pages` that nobody guards yet at every title
    /// view, ahead of the arm that follows once the card has them (module
    /// docs). A no-op with the switch off. A few pages at a time, their
    /// protect shards held. Sorted pages take the fewest calls.
    ///
    /// **Locks.** As [`with_protection`](Engine::with_protection)'s: xmem's
    /// `PHYSICAL` may be held, no lock of the engine's.
    pub fn prearm(&self, pages: &[PhysPage], why: Early) {
        if !prearm_on() {
            return;
        }
        let Some(protector) = self.protector.get() else {
            return;
        };
        // Whoever wants one of the pages waits for its part: long parts only
        // where a run is one call.
        let most = if self.run_cost.joins() {
            p99::ARM_CHUNK
        } else {
            p99::ARM_CHUNK_SHARED
        };
        let ends = arm_parts::cut(pages, p99::ARM_CHUNK_SHARED, most, |a, b| {
            arm_parts::follows(*a, *b)
        });
        // One raise for all the parts, not one each.
        let _up = crate::ceiling::raise_for_mem();
        for some in arm_parts::ranges(&ends) {
            self.prearm_some(protector.as_ref(), &pages[some], why);
        }
    }

    fn prearm_some(&self, protector: &dyn Protector, some: &[PhysPage], why: Early) {
        let _held = self.lock_protect_pages(some);
        let free = self.guards.unguarded_many(some);
        let ops: Vec<GuardOp> = {
            let writes = locked(&self.kernel_holds);
            (some.iter().zip(free))
                .filter(|(p, free)| *free && !writes.contains_key(p))
                .map(|(&page, _)| GuardOp {
                    page,
                    units: u16::MAX,
                    to: Protect::WriteGuard,
                })
                .collect()
        };
        let os0 = os_protects_now();
        let did = if ops.is_empty() {
            Prearmed::default()
        } else {
            self.prearmed.store(true, Relaxed);
            protector.prearm_as(&ops)
        };
        count(usize::from(why == Early::NewView), did.pages);
        count(2, os_protects_now().saturating_sub(os0));
        count(3, did.skipped);
        count(4, some.len() as u64 - did.pages - did.cooled);
        count(5, did.cooled);
    }

    /// Before a kernel write into `range`: no page it writes is guarded early
    /// until [`end_kernel_hold`](Engine::end_kernel_hold), and those that were
    /// are open where the kernel writes. The pages held.
    pub(super) fn hold_for_kernel(&self, protector: &dyn Protector, range: Range) -> Vec<PhysPage> {
        if !prearm_on() {
            return Vec::new();
        }
        let mut pages = Vec::new();
        protector.pages_shown(range, &mut pages);
        if pages.is_empty() {
            return pages;
        }
        let _held = self.lock_protect_pages(&pages);
        {
            let mut writes = locked(&self.kernel_holds);
            for &p in &pages {
                *writes.entry(p).or_insert(0) += 1;
            }
        }
        // (No page was ever guarded early: none to open.)
        if self.prearmed.load(Relaxed) {
            // Of a page a watch took since, the units it left open: they may be
            // closed at the view still.
            let open = self.guards.open_units_many(&pages);
            let ops: Vec<GuardOp> = (pages.iter().zip(open))
                .filter(|(_, units)| *units != 0)
                .map(|(&page, units)| GuardOp {
                    page,
                    units,
                    to: Protect::Open,
                })
                .collect();
            if !ops.is_empty() {
                let os0 = os_protects_now();
                protector.protect_in_range_as(Vp::Kernel, &ops, range);
                count(7, os_protects_now().saturating_sub(os0));
            }
        }
        pages
    }

    /// The kernel write over `pages` has ended.
    pub(super) fn end_kernel_hold(&self, pages: &[PhysPage]) {
        if pages.is_empty() {
            return;
        }
        let mut writes = locked(&self.kernel_holds);
        for p in pages {
            if let Some(n) = writes.get_mut(p) {
                *n -= 1;
                if *n == 0 {
                    writes.remove(p);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::note_os_protects;
    use crate::{Backing, PAGE, Producer, SectionId};
    use std::collections::HashMap;
    use std::sync::Arc;

    const A: u64 = 1 << 34;

    fn pg(page: u32) -> PhysPage {
        PhysPage {
            section: SectionId(1),
            page,
        }
    }

    /// xmem's protector as far as this goes: one view a page, at `A`, with a
    /// shadow of what was set there, and an OS call a page that changes.
    #[derive(Default)]
    struct Shadowed {
        read_only: Mutex<HashMap<PhysPage, u16>>,
        calls: AtomicU64,
    }

    impl Shadowed {
        fn units(&self, p: PhysPage) -> u16 {
            locked(&self.read_only).get(&p).copied().unwrap_or(0)
        }
        fn take_calls(&self) -> u64 {
            self.calls.swap(0, Relaxed)
        }
    }

    struct ByShadow(Arc<Shadowed>);

    impl Protector for ByShadow {
        fn protect(&self, ops: &[GuardOp]) {
            let mut map = locked(&self.0.read_only);
            for op in ops {
                let was = map.entry(op.page).or_insert(0);
                let now = match op.to {
                    Protect::Open => *was & !op.units,
                    _ => *was | op.units,
                };
                if *was != now {
                    *was = now;
                    self.0.calls.fetch_add(1, Relaxed);
                    note_os_protects(1);
                }
            }
        }

        fn pages_shown(&self, range: Range, out: &mut Vec<PhysPage>) {
            let first = (range.start - A) / PAGE;
            let last = (range.end - 1 - A) / PAGE;
            out.extend((first..=last).map(|k| pg(k as u32)));
        }
    }

    fn rig(n: u32) -> (Engine, Arc<Shadowed>) {
        let e = Engine::new(Range::new(A, 64 * PAGE));
        let os = Arc::new(Shadowed::default());
        e.set_protector(Box::new(ByShadow(os.clone())));
        for k in 0..n {
            e.map(A + u64::from(k) * PAGE, pg(k));
        }
        (e, os)
    }

    /// Backs pages `0..n` as a release does.
    fn back(e: &Engine, n: u32) {
        let plan = e.begin_submission(1, &[Range::new(A, u64::from(n) * PAGE)]);
        assert_eq!(plan.back.len(), n as usize);
        for (k, &p) in plan.back.iter().enumerate() {
            e.backed(
                p,
                Backing {
                    block: 0,
                    page: k as u32,
                },
            );
        }
        let ops = e.arm_split_fresh(&plan, true).expect("new pages");
        e.arm_protect(&ops);
    }

    #[test]
    fn prearm_leaves_the_arm_nothing_to_call() {
        let (e, os) = rig(8);
        let pages: Vec<_> = (0..8).map(pg).collect();
        e.prearm(&pages, Early::Written);
        assert_eq!(os.take_calls(), 8);
        // Nobody's in the table until the card has them.
        assert!(pages.iter().all(|&p| e.guards.tracked(p).is_none()));
        back(&e, 8);
        assert_eq!(os.take_calls(), 0, "guarded already");
        for &p in &pages {
            assert_eq!(os.units(p), u16::MAX);
            assert_eq!(e.guards.armed_mask(p), u16::MAX);
        }
        // The guards are the table's now: a store is recorded and pushed.
        let t = e.on_touch(pg(3), 0x2000, true);
        assert!(matches!(t, crate::engine::Touch::Opened(_)));
        assert_ne!(os.units(pg(3)), u16::MAX);
        let plan = e.begin_submission(2, &[]);
        assert!(plan.push.runs.iter().any(|r| r.page == pg(3)));
    }

    /// A long write is guarded in parts; a thread below the ceiling is raised
    /// and put back once for all of them.
    #[test]
    fn prearm_raises_a_low_thread_once() {
        crate::ceiling::tests::on_thread(true, || {
            let n = 3 * p99::ARM_CHUNK as u32;
            let e = Engine::new(Range::new(A, u64::from(n) * PAGE));
            e.set_protector(Box::new(ByShadow(Arc::default())));
            let pages: Vec<_> = (0..n).map(pg).collect();
            crate::ceiling::raises_of_this_thread();
            e.prearm(&pages, Early::Written);
            assert_eq!(crate::ceiling::raises_of_this_thread(), 1);
        });
    }

    #[test]
    fn prearm_touches_no_page_that_is_guarded() {
        let (e, os) = rig(2);
        back(&e, 1);
        assert_eq!(os.take_calls(), 1);
        // The title opened a unit: the table's word, not a write's.
        let _ = e.on_touch(pg(0), 0, true);
        assert_eq!(os.take_calls(), 1);
        let open = os.units(pg(0));
        e.prearm(&[pg(0), pg(1)], Early::Written);
        assert_eq!(os.units(pg(0)), open, "a stream into a backed page");
        assert_eq!(os.units(pg(1)), u16::MAX);
    }

    /// `ReadFile` into a page guarded early: it is open before the kernel
    /// writes, and stays so whatever DirectStorage finishes meanwhile.
    #[test]
    fn prearm_waits_for_kernel_writes() {
        let (e, os) = rig(3);
        let pages = [pg(0), pg(1), pg(2)];
        e.prearm(&pages, Early::Written);
        let w = Range::new(A + PAGE + 0x100, 0x200);
        let first = e.kernel_will_write(w);
        assert_eq!(os.units(pg(1)), 0, "open for the kernel");
        assert_eq!(os.units(pg(0)), u16::MAX);
        let second = e.kernel_will_write(w);
        e.prearm(&pages, Early::Written);
        assert_eq!(os.units(pg(1)), 0);
        e.kernel_wrote(first);
        e.prearm(&pages, Early::Written);
        assert_eq!(os.units(pg(1)), 0, "the other write goes on");
        e.kernel_wrote(second);
        assert!(locked(&e.kernel_holds).is_empty());
        e.prearm(&pages, Early::Written);
        assert_eq!(os.units(pg(1)), u16::MAX);
    }

    /// Early guards, arms, kernel writes and streams on the same pages from
    /// several threads: no deadlock, and at the end every backed page is
    /// guarded where the table says so.
    #[test]
    fn prearm_with_everything_else_at_once() {
        let (e, os) = rig(32);
        let pages: Vec<_> = (0..32).map(pg).collect();
        std::thread::scope(|s| {
            s.spawn(|| {
                for _ in 0..200 {
                    e.prearm(&pages, Early::Written);
                }
            });
            s.spawn(|| {
                for i in 0..400u64 {
                    let w = e.kernel_will_write(Range::new(A + i % 32 * PAGE, 0x1000));
                    e.kernel_wrote(w);
                }
            });
            s.spawn(|| {
                for i in 0..400u32 {
                    let _ = e.on_touch(pg(i % 32), 0, true);
                    e.record(Range::new(A, PAGE), Producer::DirectStorage);
                }
            });
            s.spawn(|| back(&e, 32));
        });
        for &p in &pages {
            let armed = e.guards.armed_mask(p);
            assert_eq!(os.units(p) & armed, armed, "{p:?}");
        }
    }
}
