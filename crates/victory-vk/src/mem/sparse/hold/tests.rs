use ash::vk;
use victory_mem::{Backing, Bind, PAGE, Range};

use super::super::tests::cpu_pool;
use super::super::{BindWhat, POOL_BASE, POOL_SIZE, SparsePool};
use super::{
    Change, DRAIN_MIN, DRAIN_RUNS, DRY_MIN, FULL_RUNS, HOLD_FRAMES, Hold, IDLE_FRAMES, Lanes,
    QUIET_FRAMES, hold_cap, parse_batch, sparse_hold_on,
};
use crate::mem::release::TransferSlot;

fn bk(page: u32) -> Backing {
    Backing { block: 0, page }
}

fn va(page: u64) -> u64 {
    POOL_BASE + page * PAGE
}

fn to(page: u64, b: Option<Backing>) -> Bind {
    Bind {
        va: va(page),
        to: b,
    }
}

/// A pool with the hold on whose pages `0..n` show backings `0..n`.
fn pool(n: u32) -> SparsePool {
    let mut p = cpu_pool();
    p.hold = Hold::new(true);
    p.hold.split = true;
    p.hold.batch = 0;
    let binds: Vec<Bind> = (0..n).map(|i| to(u64::from(i), Some(bk(i)))).collect();
    p.bind_release(&binds, &[], &[], &|_| false, 0);
    let (what, wait) = flush(&mut p, 1, [0, 0]).expect("fresh binds");
    assert_eq!((what, wait), (BindWhat::Map, [0, 0]));
    p
}

/// Its second flush: the pages of the drain that follows (`busy`: a bind of the
/// release's own), as bind `value`.
fn drain(p: &mut SparsePool, value: u64, busy: bool) -> Vec<u64> {
    if !p.queue_held(busy) {
        return Vec::new();
    }
    assert!(p.alone());
    let mut pages: Vec<u64> = p.queue.before.keys().map(|o| o / PAGE).collect();
    pages.sort_unstable();
    assert_eq!(flush(p, value, [99, 99]), Some((BindWhat::Held, [0, 0])));
    assert!(!p.alone());
    pages
}

/// What `MemRelease::flush_binds` does, without a driver: what was sent as
/// bind `value`, and the graphics and compute values it waits for.
fn flush(p: &mut SparsePool, value: u64, readers: [u64; 2]) -> Option<(BindWhat, [u64; 2])> {
    p.prune();
    if !p.pending() {
        return None;
    }
    let done = p.hold.lanes.done;
    let w = p.remap_waits(readers, done, None, &|_, _| 0);
    let null = vk::Semaphore::null();
    let slot = TransferSlot {
        queue: vk::Queue::null(),
        semaphore: null,
        value,
        prev: value - 1,
        readers: [(null, readers[0]), (null, readers[1])],
        done,
        items: Some(null),
    };
    let call = p.prepare_flush(&slot, w.full.is_none().then_some(w.wait));
    Some((call.what(), w.wait))
}

fn done(p: &mut SparsePool, g: u64, binds_done: u64) {
    p.note_lanes(Lanes {
        done: [g, 0],
        binds_done,
        ..Lanes::default()
    });
}

fn unmap(page: u64, pinned: bool) -> Change {
    Change {
        va: va(page),
        mapped: false,
        pinned,
    }
}

const NO_PIN: &dyn Fn(u64) -> bool = &|_| false;

#[test]
fn vk_cpu_a_held_bind_goes_alone_once_read_and_its_backing_waits_for_it() {
    if !sparse_hold_on() {
        return;
    }
    let mut p = pool(2);
    p.stamp(0, 10, 0, PAGE);
    done(&mut p, 9, 1);
    p.bind_release(&[to(0, None)], &[], &[], NO_PIN, 1);
    assert_eq!(flush(&mut p, 2, [10, 0]), None, "held");
    assert_eq!(p.target(bk(0)), None, "never a copy target");
    assert_eq!(p.settle_free(vec![bk(0), bk(7)]), vec![bk(7)]);
    assert_eq!(p.owed_bytes(), PAGE);
    // Old enough, but graphics 10 reads it still.
    p.bind_release(&[], &[], &[], NO_PIN, 1 + HOLD_FRAMES);
    assert_eq!(flush(&mut p, 2, [10, 0]), None);
    assert_eq!(drain(&mut p, 2, false), []);
    // Weak names of the address meanwhile say nothing about the old bytes.
    p.stamp_weak(0, 12, 0, 8 * PAGE);
    done(&mut p, 10, 1);
    p.bind_release(&[], &[], &[], NO_PIN, 2 + HOLD_FRAMES);
    assert_eq!(drain(&mut p, 2, false), [0]);
    assert_eq!(p.settle_free(vec![]), vec![], "sent, not landed");
    // A list that names the page before the bind lands waits for it.
    assert_eq!(p.flight_wait(&[Range::new(va(0) + 8, 4)]), 2);
    assert_eq!(p.flight_wait(&[Range::new(va(1), 4)]), 0);
    done(&mut p, 10, 2);
    assert_eq!(p.flight_wait(&[Range::new(va(0), 4)]), 0);
    assert_eq!(p.settle_free(vec![]), vec![bk(0)]);
    assert_eq!(p.owed_bytes(), 0);
}

#[test]
fn vk_cpu_held_binds_ride_a_flush_only_when_they_add_no_wait() {
    if !sparse_hold_on() {
        return;
    }
    let mut p = pool(3);
    p.set_hold_split(false);
    p.stamp(0, 4, 0, PAGE);
    p.stamp(0, 9, PAGE, PAGE);
    done(&mut p, 4, 1);
    p.bind_release(&[to(0, None), to(1, None)], &[], &[], NO_PIN, 1);
    assert_eq!(flush(&mut p, 2, [9, 0]), None);
    // A fresh page is bound next frame: page 0's reader is done, 1's not.
    p.bind_release(&[to(5, Some(bk(9)))], &[], &[], NO_PIN, 2);
    assert!(!p.alone(), "the batch waits for its fresh page");
    assert_eq!(flush(&mut p, 2, [9, 0]), Some((BindWhat::Remap, [0, 0])));
    assert_eq!(p.settle_free(vec![bk(0), bk(1)]), vec![bk(0)]);
}

#[test]
fn vk_cpu_a_later_bind_replaces_a_held_one() {
    if !sparse_hold_on() {
        return;
    }
    let mut p = pool(2);
    p.stamp(0, 6, 0, 2 * PAGE);
    p.bind_release(&[to(0, None), to(1, None)], &[], &[], NO_PIN, 1);
    assert_eq!(flush(&mut p, 2, [6, 0]), None);
    // Page 0 back on its old backing: nothing to send, and it can be read
    // again, so its later readers count.
    p.bind_release(&[to(0, Some(bk(0)))], &[], &[], NO_PIN, 2);
    assert_eq!(flush(&mut p, 2, [6, 0]), None);
    assert_eq!(p.target(bk(0)), Some(0));
    p.stamp_weak(0, 8, 0, 2 * PAGE);
    // Page 1 on a new one: a remap that waits for the old readers only.
    p.bind_release(&[to(1, Some(bk(9)))], &[], &[], NO_PIN, 3);
    let got = flush(&mut p, 2, [8, 0]);
    assert_eq!(got, Some((BindWhat::RemapWaits, [6, 0])));
    p.bind_release(&[to(0, Some(bk(10)))], &[], &[], NO_PIN, 4);
    let got = flush(&mut p, 3, [8, 0]);
    assert_eq!(got, Some((BindWhat::RemapWaits, [8, 0])));
}

#[test]
fn vk_cpu_a_named_or_pinned_page_is_not_held() {
    if !sparse_hold_on() {
        return;
    }
    let mut p = pool(3);
    let named = [Range::new(va(0) + 0x100, 4)];
    let pin1: &dyn Fn(u64) -> bool = &|a| a == va(1);
    p.bind_release(
        &[to(0, None), to(1, None), to(2, None)],
        &[],
        &named,
        pin1,
        1,
    );
    // Page 2 is held, and does not go with the other two.
    assert_eq!(p.hold.held.keys().copied().collect::<Vec<_>>(), [2 * PAGE]);
    assert!(!p.alone());
    assert_eq!(p.queue.before.len(), 2);
    assert_eq!(flush(&mut p, 2, [0, 0]), Some((BindWhat::Remap, [0, 0])));
    // A held page that a later release names goes ahead of that release.
    let mut p = pool(1);
    p.stamp(0, 3, 0, PAGE);
    p.bind_release(&[to(0, None)], &[], &[], NO_PIN, 1);
    assert_eq!(flush(&mut p, 2, [3, 0]), None);
    p.bind_release(&[], &[], &named, NO_PIN, 2);
    assert!(!p.alone());
    let got = flush(&mut p, 2, [3, 0]);
    assert_eq!(got, Some((BindWhat::RemapWaits, [3, 0])));
}

#[test]
fn vk_cpu_an_unmap_freezes_the_readers_of_a_page() {
    if !sparse_hold_on() {
        return;
    }
    let mut p = pool(4);
    p.set_exact_wait(false);
    p.note_handed([7, 5]);
    p.stamp_weak(0, 5, 0, 4 * PAGE);
    // 0: unmapped. 1: unmapped while pinned. 2: unmapped, named strongly
    // later. 3: unmapped and mapped back.
    let c = [
        unmap(0, false),
        unmap(1, true),
        unmap(2, false),
        unmap(3, false),
    ];
    p.bind_release(&[], &c, &[], NO_PIN, 1);
    p.bind_release(
        &[],
        &[Change {
            va: va(3),
            mapped: true,
            pinned: false,
        }],
        &[],
        NO_PIN,
        2,
    );
    p.stamp_weak(0, 20, 0, 4 * PAGE);
    p.stamp(0, 15, 2 * PAGE + 0x40, 4);
    let all_pinned: &dyn Fn(u64) -> bool = &|_| true;
    let cases = [(0, [5, 0]), (1, [7, 5]), (2, [15, 0]), (3, [20, 0])];
    for (value, (page, want)) in (2..).zip(cases) {
        p.bind_release(&[to(page, Some(bk(20 + page as u32)))], &[], &[], NO_PIN, 3);
        p.prune();
        assert_eq!(p.remap_pinned(all_pinned), page == 3, "page {page}");
        let w = p.remap_waits([20, 9], [0, 0], None, &|_, _| 0);
        assert_eq!(w.wait, want, "page {page}");
        assert!(p.hold.frozen.contains_key(&(page * PAGE)) == (page != 3));
        flush(&mut p, value, [20, 9]);
        assert!(!p.hold.frozen.contains_key(&(page * PAGE)), "spent");
    }
}

#[test]
fn vk_cpu_a_remap_waits_for_the_copy_back_of_its_page_only() {
    let mut p = pool(2);
    let lanes = |items, items_done| Lanes {
        items,
        items_done,
        ..Lanes::default()
    };
    p.note_copied(PAGE);
    p.note_lanes(lanes(4, 3));
    p.bind(&[to(0, Some(bk(8)))]);
    p.prune();
    assert_eq!(p.item_wait(false), 0, "page 0 was not copied");
    assert_eq!(p.item_wait(true), 4, "a full wait takes the last item");
    flush(&mut p, 2, [0, 0]);
    // Later items are not the copy-back's.
    p.note_lanes(lanes(9, 3));
    p.bind(&[to(1, Some(bk(9)))]);
    p.prune();
    assert_eq!(p.item_wait(false), 4);
    flush(&mut p, 3, [0, 0]);
    p.note_lanes(lanes(9, 4));
    p.bind(&[to(1, None)]);
    p.prune();
    assert_eq!(p.item_wait(false), 0, "done");
}

#[test]
fn vk_cpu_held_binds_are_bounded() {
    if !sparse_hold_on() {
        return;
    }
    // Whatever the memory pressure another test sets.
    let most = 2 * hold_cap(crate::mem::VramPressure::Normal) as u32;
    let mut p = pool(most);
    p.set_hold_split(false);
    p.stamp(0, 9, 0, POOL_SIZE);
    let zero: Vec<Bind> = (0..u64::from(most)).map(|i| to(i, None)).collect();
    p.bind_release(&zero, &[], &[], NO_PIN, 1);
    assert!(p.alone());
    let got = flush(&mut p, 2, [9, 0]);
    assert_eq!(got, Some((BindWhat::Held, [9, 0])), "all, with their wait");
    assert!(p.hold.held.is_empty());
}

/// Every second page of `0..2 * n`, dropped in frame 1: a run each.
fn scattered(n: u32) -> SparsePool {
    let mut p = pool(2 * n);
    let zero: Vec<Bind> = (0..u64::from(n)).map(|i| to(2 * i, None)).collect();
    p.bind_release(&zero, &[], &[], NO_PIN, 1);
    assert_eq!(flush(&mut p, 2, [0, 0]), None, "all held");
    p
}

#[test]
fn vk_cpu_a_needed_flush_carries_no_held_bind() {
    if !sparse_hold_on() {
        return;
    }
    let mut p = scattered(100);
    // Old enough, with no reader left: the needed bind goes without them.
    p.bind_release(&[to(500, Some(bk(900)))], &[], &[], NO_PIN, 20);
    assert_eq!(p.queue.runs.len(), 1);
    assert_eq!(flush(&mut p, 2, [0, 0]), Some((BindWhat::Map, [0, 0])));
    assert_eq!(p.hold.held.len(), 100);
    assert_eq!(drain(&mut p, 3, true).len(), 100, "behind it");
    // One that a list names goes ahead of that list, and only that one.
    let mut p = scattered(100);
    let named = [Range::new(va(4), 8), Range::new(va(4) + 64, 8)];
    p.bind_release(&[], &[], &named, NO_PIN, 20);
    assert_eq!(
        p.queue.before.keys().copied().collect::<Vec<_>>(),
        [4 * PAGE]
    );
    assert_eq!(flush(&mut p, 2, [0, 0]), Some((BindWhat::Remap, [0, 0])));
    assert_eq!(p.hold.held.len(), 99);
}

#[test]
fn vk_cpu_drains_are_short_and_one_at_a_time() {
    if !sparse_hold_on() {
        return;
    }
    let n = DRAIN_RUNS as u32 + 40;
    let mut p = scattered(n);
    let frame = |p: &mut SparsePool, f: u32| p.bind_release(&[], &[], &[], NO_PIN, f);
    frame(&mut p, HOLD_FRAMES);
    assert_eq!(drain(&mut p, 2, false), [], "young");
    // Old, but this release has sent a bind: rather behind a quiet one.
    frame(&mut p, 1 + HOLD_FRAMES);
    assert_eq!(drain(&mut p, 2, true), []);
    let first = drain(&mut p, 2, false);
    assert_eq!(
        first,
        (0..DRAIN_RUNS as u64).map(|i| 2 * i).collect::<Vec<_>>()
    );
    // One a frame, and none while that one is on its way.
    assert_eq!(drain(&mut p, 3, false), []);
    frame(&mut p, 2 + HOLD_FRAMES);
    assert_eq!(drain(&mut p, 3, false), []);
    done(&mut p, 0, 2);
    // Page 0 is held again meanwhile, and the drain goes on where it was.
    p.bind_release(
        &[to(0, Some(bk(0)))],
        &[],
        &[],
        NO_PIN,
        1 + HOLD_FRAMES + QUIET_FRAMES,
    );
    flush(&mut p, 3, [0, 0]);
    p.bind_release(
        &[to(0, None)],
        &[],
        &[],
        NO_PIN,
        1 + HOLD_FRAMES + QUIET_FRAMES,
    );
    let rest = drain(&mut p, 4, true);
    assert_eq!(
        (rest.len(), rest.first(), rest.last()),
        (41, Some(&0), Some(&u64::from(2 * n - 2)))
    );
    assert!(p.hold.held.is_empty());
}

#[test]
fn vk_cpu_a_drain_waits_for_no_reader_and_for_enough_pages() {
    if !sparse_hold_on() {
        return;
    }
    let cap = hold_cap(crate::mem::VramPressure::Normal) as u32;
    let mut p = scattered(cap / 2);
    // All but a few are read by graphics 7, and the last by a copy-back.
    let read = u64::from(cap) - 2 * (DRAIN_MIN as u64 - 1);
    p.stamp(0, 7, 0, read * PAGE);
    done(&mut p, 6, 1);
    p.note_copied((u64::from(cap) - 2) * PAGE);
    p.bind_release(&[], &[], &[], NO_PIN, 2);
    assert_eq!(drain(&mut p, 2, false), [], "too few are ready");
    p.bind_release(&[], &[], &[], NO_PIN, 1 + HOLD_FRAMES);
    let got = drain(&mut p, 2, false);
    assert_eq!(got.len(), DRAIN_MIN - 2);
    assert!(got[0] >= read);
}

#[test]
fn vk_cpu_drains_grow_with_what_is_held() {
    if !sparse_hold_on() {
        return;
    }
    let cap = hold_cap(crate::mem::VramPressure::Normal) as u32;
    let high = crate::mem::vram_pressure() >= crate::mem::VramPressure::High;
    let mut p = scattered(2 * cap);
    p.bind_release(&[], &[], &[], NO_PIN, 2);
    let got = drain(&mut p, 2, true).len();
    // (Another test may hold the card near its budget: a lower cap.)
    assert!(got == FULL_RUNS || high, "{got}");
    // One still on its way does not stop the next.
    p.bind_release(&[], &[], &[], NO_PIN, 3);
    assert!(!drain(&mut p, 3, true).is_empty() || high);
    let mut p = scattered(5 * cap);
    p.bind_release(&[], &[], &[], NO_PIN, 2);
    assert_eq!(drain(&mut p, 2, true).len(), FULL_RUNS, "never all at once");
}

fn mapped(page: u64) -> Change {
    Change {
        va: va(page),
        mapped: true,
        pinned: false,
    }
}

#[test]
fn vk_cpu_a_page_the_title_replaced_waits_for_strong_names_only() {
    if !sparse_hold_on() {
        return;
    }
    // A name of GiBs at graphics 9 and, on page 1, a list's own at 6 and one
    // of compute's at 2. Page 2 is pinned, with 11 and 4 handed out.
    let make = |exact: bool| {
        let mut p = pool(5);
        p.set_exact_wait(exact);
        p.note_handed([11, 4]);
        p.stamp_weak(0, 9, 0, POOL_SIZE);
        p.stamp(0, 6, PAGE, 4);
        p.stamp(1, 2, PAGE, 4);
        p
    };
    let cases = [
        // (page, changes, waits by exact names, by all)
        (0, vec![unmap(0, false), mapped(0)], [0, 0], [9, 0]),
        (1, vec![unmap(1, false), mapped(1)], [6, 2], [9, 2]),
        (2, vec![unmap(2, true), mapped(2)], [0, 0], [11, 4]),
        // Mapped over, with no unmap.
        (3, vec![mapped(3)], [0, 0], [9, 0]),
        // The title did nothing (a page the reclaim took, backed again).
        (4, vec![], [9, 0], [9, 0]),
    ];
    for (page, changes, exact, all) in cases {
        for (on, want) in [(true, exact), (false, all)] {
            let mut p = make(on);
            let new = [to(page, Some(bk(20)))];
            p.bind_release(&new, &changes, &[], NO_PIN, 1);
            let what = if want == [0, 0] {
                BindWhat::Remap
            } else {
                BindWhat::RemapWaits
            };
            assert_eq!(flush(&mut p, 2, [11, 4]), Some((what, want)), "page {page}");
        }
    }
    // Together: the page with a strong reader holds the batch, no longer.
    let mut p = make(true);
    let both = [to(0, Some(bk(20))), to(1, Some(bk(21)))];
    p.bind_release(&both, &[unmap(0, false), unmap(1, false)], &[], NO_PIN, 1);
    let got = flush(&mut p, 2, [11, 4]);
    assert_eq!(got, Some((BindWhat::RemapWaits, [6, 2])));
}

#[test]
fn vk_cpu_a_page_that_we_took_waits_for_every_name() {
    if !sparse_hold_on() {
        return;
    }
    // The title maps the same page again as the reclaim takes its backing.
    let mut p = pool(2);
    p.set_exact_wait(true);
    p.stamp_weak(0, 9, 0, POOL_SIZE);
    p.note_taken([bk(0)].into_iter());
    p.bind_release(&[to(0, None)], &[mapped(0)], &[], NO_PIN, 1);
    assert_eq!(flush(&mut p, 2, [9, 0]), None, "held");
    // Nothing of this release's, but the next one's backing.
    p.note_taken([].into_iter());
    p.bind_release(&[to(0, Some(bk(20)))], &[], &[], NO_PIN, 2);
    let got = flush(&mut p, 2, [9, 0]);
    assert_eq!(got, Some((BindWhat::RemapWaits, [9, 0])));
    // Held by us, then unmapped by the title: its readers are done.
    p.note_taken([bk(1)].into_iter());
    p.bind_release(&[to(1, None)], &[], &[], NO_PIN, 3);
    assert_eq!(flush(&mut p, 3, [9, 0]), None, "held");
    p.note_taken([].into_iter());
    let new = [to(1, Some(bk(21)))];
    p.bind_release(&new, &[unmap(1, false)], &[], NO_PIN, 4);
    let got = flush(&mut p, 3, [9, 0]);
    assert_eq!(got, Some((BindWhat::Remap, [0, 0])));
}

/// Frame `f` of a pool with `free` pages in its list, `freed` let go.
fn frame(p: &mut SparsePool, f: u32, free: usize, freed: &[u64]) {
    p.free_count = free;
    let zero: Vec<Bind> = freed.iter().map(|&i| to(i, None)).collect();
    p.bind_release(&zero, &[], &[], NO_PIN, f);
    assert_eq!(flush(p, 1000, [0, 0]), None);
    let back = freed.iter().map(|&i| bk(i as u32)).collect();
    assert_eq!(p.settle_free(back), []);
}

#[test]
fn vk_cpu_a_batched_drain_waits_until_it_is_worth_a_flush() {
    if !sparse_hold_on() {
        return;
    }
    assert_eq!(parse_batch(None), 512);
    assert_eq!(parse_batch(Some("0")), 0);
    assert_eq!(parse_batch(Some("off")), 0);
    assert_eq!(parse_batch(Some(" 48 ")), 768);
    // (128: the same at any memory pressure another test sets.)
    const PLENTY: usize = 1 << 20;
    let make = || {
        let mut p = pool(1200);
        p.set_hold_batch(128);
        p
    };
    let list = |r: std::ops::Range<u64>| r.collect::<Vec<u64>>();
    // Few freed pages: not for long, then all of them.
    let mut p = make();
    frame(&mut p, 1, PLENTY, &list(0..100));
    for f in [2, 1 + HOLD_FRAMES, IDLE_FRAMES] {
        frame(&mut p, f, PLENTY, &[]);
        assert_eq!(drain(&mut p, 2, false), [], "frame {f}");
    }
    frame(&mut p, 1 + IDLE_FRAMES, PLENTY, &[]);
    assert_eq!(drain(&mut p, 2, false).len(), 100);
    // Enough of them: behind a release with no bind of its own, or any soon.
    let mut p = make();
    frame(&mut p, 1, PLENTY, &list(0..128));
    assert_eq!(drain(&mut p, 2, false), list(0..128));
    let mut p = make();
    frame(&mut p, 1, PLENTY, &list(0..128));
    assert_eq!(drain(&mut p, 2, true), []);
    frame(&mut p, 1 + QUIET_FRAMES, PLENTY, &[]);
    assert_eq!(drain(&mut p, 2, true).len(), 128);
    // A list nearly dry: at once, but one at a time.
    let mut p = make();
    p.set_hold_batch(512);
    frame(&mut p, 1, 0, &list(0..DRY_MIN as u64 - 1));
    assert_eq!(drain(&mut p, 2, true), []);
    frame(&mut p, 2, 0, &list(200..203));
    assert_eq!(drain(&mut p, 2, true).len(), DRY_MIN + 2);
    frame(&mut p, 3, 0, &list(300..310));
    assert_eq!(drain(&mut p, 3, true), [], "one is on its way");
    // Pages that free nothing stay behind, and the longest runs go first.
    let mut p = make();
    let zero: Vec<Bind> = (0..64).map(|i| to(i, None)).collect();
    p.bind_release(&zero, &[], &[], NO_PIN, 1);
    assert_eq!(flush(&mut p, 2, [0, 0]), None);
    p.zero_span = 1 << 30;
    let mut some: Vec<u64> = (0..FULL_RUNS as u64).map(|i| 100 + 2 * i).collect();
    some.extend(700..732);
    frame(&mut p, 2, PLENTY, &some);
    let got = drain(&mut p, 2, false);
    assert_eq!(got.len(), FULL_RUNS - 1 + 32);
    assert_eq!((got[0], got.last()), (100, Some(&731)));
}

/// What freed pages cost the queue in a drive: 8 freed a frame, scattered, as
/// each drain lands two frames later.
#[test]
fn vk_cpu_batched_drains_are_few_and_what_they_owe_is_bounded() {
    if !sparse_hold_on() {
        return;
    }
    const FRAMES: u32 = 2000;
    let run = |batch: usize| {
        let mut p = pool(8 * FRAMES * 2);
        p.set_hold_batch(batch);
        let (mut n, mut value, mut most, mut came) = (0, 1, 0, 0);
        let mut sent = std::collections::VecDeque::new();
        for f in 1..FRAMES {
            while sent.front().is_some_and(|&(at, _)| at + 2 <= f) {
                done(&mut p, 0, sent.pop_front().unwrap().1);
            }
            p.free_count = 1 << 20;
            let at = |i: u32| u64::from((f * 8 + i) * 2);
            let zero: Vec<Bind> = (0..8).map(|i| to(at(i), None)).collect();
            p.bind_release(&zero, &[], &[], NO_PIN, f);
            assert_eq!(flush(&mut p, value + 1, [0, 0]), None);
            if !drain(&mut p, value + 1, f % 3 != 0).is_empty() {
                value += 1;
                n += 1;
                sent.push_back((f, value));
            }
            let free = (0..8).map(|i| bk(at(i) as u32)).collect();
            came += p.settle_free(free).len();
            most = most.max(p.owed_bytes() / PAGE);
        }
        assert!(came as u64 + most >= u64::from(FRAMES - 1) * 8);
        (n, most)
    };
    let (each, _) = run(0);
    let (batched, most) = run(512);
    assert!(batched * 3 <= each, "{batched} drains, {each} before");
    assert!(most <= 1024, "{most} pages owed");
}
