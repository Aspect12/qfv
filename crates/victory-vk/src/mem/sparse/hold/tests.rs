use ash::vk;
use victory_mem::{Backing, Bind, PAGE, Range};

use super::super::tests::cpu_pool;
use super::super::{BindWhat, POOL_BASE, POOL_SIZE, SparsePool};
use super::{Change, HOLD_FRAMES, Hold, Lanes, hold_cap, sparse_hold_on};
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
    let binds: Vec<Bind> = (0..n).map(|i| to(u64::from(i), Some(bk(i)))).collect();
    p.bind_release(&binds, &[], &[], &|_| false, 0);
    let (what, wait) = flush(&mut p, 1, [0, 0]).expect("fresh binds");
    assert_eq!((what, wait), (BindWhat::Map, [0, 0]));
    p
}

/// What `MemRelease::flush_binds` does, without a driver: what was sent as
/// bind `value`, and the graphics and compute values it waits for.
fn flush(p: &mut SparsePool, value: u64, readers: [u64; 2]) -> Option<(BindWhat, [u64; 2])> {
    p.prune();
    if !p.pending() {
        return None;
    }
    let done = p.hold.lanes.done;
    let w = p.remap_waits(readers, done, false, &|_, _| 0);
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
    // Weak names of the address meanwhile say nothing about the old bytes.
    p.stamp_weak(0, 12, 0, 8 * PAGE);
    done(&mut p, 10, 1);
    p.bind_release(&[], &[], &[], NO_PIN, 2 + HOLD_FRAMES);
    assert!(p.alone());
    assert_eq!(flush(&mut p, 2, [12, 0]), Some((BindWhat::Held, [0, 0])));
    assert!(!p.alone());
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
    assert_eq!(p.hold.held.keys().copied().collect::<Vec<_>>(), []);
    // Page 2 was held, and rode with the other two (it has no reader).
    assert!(!p.alone());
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
        let w = p.remap_waits([20, 9], [0, 0], false, &|_, _| 0);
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
    p.stamp(0, 9, 0, POOL_SIZE);
    let zero: Vec<Bind> = (0..u64::from(most)).map(|i| to(i, None)).collect();
    p.bind_release(&zero, &[], &[], NO_PIN, 1);
    assert!(p.alone());
    let got = flush(&mut p, 2, [9, 0]);
    assert_eq!(got, Some((BindWhat::Held, [9, 0])), "all, with their wait");
    assert!(p.hold.held.is_empty());
}
