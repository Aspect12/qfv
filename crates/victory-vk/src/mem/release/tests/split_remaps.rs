//! `VICTORY_VK_SPARSE_STRONG_MAX_MB`, `VICTORY_VK_SPARSE_DEFER` and
//! `VICTORY_VK_SPARSE_SPLIT_WAIT` on the card. Graphics work that "runs" is a
//! value of the rig's graphics timeline that the host has not signalled yet.

use super::*;
use crate::mem::sparse::BindWhat;
use crate::mem::sparse::hold::{Lanes, sparse_hold_on, unmap_stamp_on};
use crate::mem::sparse::strong;

const SHORT: u64 = 100_000_000;

fn rig(k: &'static Kit, slot: u64) -> Rig {
    let rig = Rig::new(k, slot, RING, false);
    let mut pool = lock_pool(&rig.pool);
    pool.set_hold(true);
    pool.set_defer(true);
    pool.set_split_wait(true);
    pool.set_exact_wait(true);
    drop(pool);
    rig
}

fn end(rig: Rig) {
    lock_pool(&rig.pool).clear_hold();
    rig.finish();
}

/// A list as the recorder ends it: `named`, some of them broad for a limit of
/// `max` bytes.
fn list(named: &[Range], max: u64) -> Recorded {
    let mut l = recorded(named, &[]);
    l.named_exact = strong::narrow(named, max);
    l
}

fn page(rig: &Rig, i: u64) -> Range {
    Range::new(rig.va(i), 0x40)
}

/// `before` with graphics `given` handed out and `done` of it done; what was
/// sent, in order.
fn before(rig: &Rig, l: &Recorded, given: u64, done: u64) -> (Prepared, Vec<(u64, BindWhat)>) {
    rig.rel.note_lanes(Lanes {
        done: [done, 0],
        binds_done: rig.t.completed(&rig.k.dev).unwrap(),
        ..Lanes::default()
    });
    rig.frame.set(rig.frame.get() + 1);
    let sent = std::cell::RefCell::new(Vec::new());
    let mut inner = rig.reserve();
    let mut reserve = || TransferSlot {
        readers: [(rig.g.semaphore, given), (rig.c.semaphore, 0)],
        done: [done, 0],
        ..inner()
    };
    let send = |call: crate::mem::sparse::BindCall| {
        sent.borrow_mut().push((call.value(), call.what()));
        call.call(&rig.k.dev)
    };
    let opts = BeforeOpts {
        early: Some(&send),
        ..BeforeOpts::default()
    };
    let p = (rig.rel)
        .before_opts(&rig.k.dev, &[l], rig.frame.get(), opts, &mut reserve)
        .expect("before");
    (p, sent.into_inner())
}

/// Whether `b` is in the pool's free list.
fn is_free(rig: &Rig, b: Backing) -> bool {
    let mut pool = lock_pool(&rig.pool);
    let n = (pool.bytes().1 / PAGE) as u32;
    let probe: Vec<PhysPage> = (0..n).map(|i| rig.phys(100_000 + i)).collect();
    let got = pool.back(&rig.k.dev, &probe).unwrap();
    let got: Vec<Backing> = got.into_iter().map(|(_, b)| b).collect();
    pool.reclaim(&got);
    got.contains(&b)
}

/// A view of 64 MiB over a page that the title replaces does not hold its bind
/// up, with a limit of 16; without one it does. The old backing is kept until
/// that view's work is done either way.
#[test]
fn vk_gpu_a_broad_name_does_not_hold_up_a_replaced_page() {
    let Some(k) = Kit::for_test() else { return };
    if !unmap_stamp_on() || !sparse_hold_on() {
        return;
    }
    for (slot, max, small) in [
        (60, 16 << 20, false),
        (61, u64::MAX, false),
        // A small name of the page beside the broad one counts.
        (62, 16 << 20, true),
    ] {
        let rig = rig(k, slot);
        let gone = PhysPage {
            section: SectionId(9400 + slot as u32),
            page: 0,
        };
        rig.bytes.put(gone, pattern(7, PAGE as usize));
        rig.engine.map(rig.va(0), gone);
        let names = list(&[page(&rig, 0)], max);
        let e = rig.release(&[&names]).epoch;
        rig.retire_through(e);
        let old = rig.engine.pages.backing(gone).expect("backed");
        // Graphics 5 runs.
        let mut named = vec![Range::new(rig.va(0), 1024 * PAGE)];
        if small {
            named.push(page(&rig, 0));
        }
        let reads = list(&named, max);
        rig.rel.stamp_given(0, 5, None, &[&reads], [5, 0]);
        rig.engine.unmap(rig.va(0));
        rig.engine.drop_section(gone.section);
        rig.page_at(0, 1, 8);
        let (p, sent) = before(&rig, &reads, 5, 0);
        let at = p.binds_at.expect("the new page is bound");
        let landed = rig.t.wait(&k.dev, at, SHORT).unwrap();
        assert_eq!(landed, max != u64::MAX && !small, "slot {slot}: {sent:?}");
        if !landed {
            rig.signal_graphics(5);
        }
        rig.submit(&p);
        same(
            &rig.pool_read(rig.va(0), 64),
            &pattern(8, 64),
            "the new page",
        );
        let done = GpuEpoch([6, 0, 0]);
        rig.after_at(p, &[&names], done, done);
        for v in 1..6 {
            rig.retire_through(GpuEpoch([v, 0, 0]));
            assert!(!is_free(&rig, old), "graphics is at {v}");
        }
        rig.retire_through(done);
        assert!(is_free(&rig, old), "nothing can read it");
        if landed {
            rig.signal_graphics(5);
        }
        end(rig);
    }
}

/// The title maps a page over one that graphics still reads. A release that
/// does not touch it neither binds it nor waits; the old bytes stay and their
/// backing is kept. The one that names it waits for the reader and reads the new
/// bytes. Switched off, the first release waits.
#[test]
fn vk_gpu_a_remap_that_no_list_reaches_holds_no_release_up() {
    let Some(k) = Kit::for_test() else { return };
    if !unmap_stamp_on() || !sparse_hold_on() {
        return;
    }
    for (slot, defer) in [(63, true), (64, false)] {
        let rig = rig(k, slot);
        lock_pool(&rig.pool).set_defer(defer);
        let gone = PhysPage {
            section: SectionId(9400 + slot as u32),
            page: 0,
        };
        rig.bytes.put(gone, pattern(7, PAGE as usize));
        rig.engine.map(rig.va(0), gone);
        // Page 1 is backed, at another address.
        rig.page_at(1, 1, 8);
        let l = list(&[page(&rig, 0), page(&rig, 1)], u64::MAX);
        let e = rig.release(&[&l]).epoch;
        rig.retire_through(e);
        let old = rig.engine.pages.backing(gone).expect("backed");
        let reads = list(&[page(&rig, 0)], u64::MAX);
        rig.rel.stamp_given(0, 5, None, &[&reads], [5, 0]);
        // Page 1 moves over it, and then has no other address.
        rig.engine.map(rig.va(0), rig.phys(1));
        rig.engine.drop_section(gone.section);
        rig.engine.unmap(rig.va(1));
        // A release that needs page 2.
        rig.page_at(2, 2, 9);
        let other = list(&[page(&rig, 2)], u64::MAX);
        let (p, sent) = before(&rig, &other, 5, 4);
        let at = p.binds_at.expect("page 2");
        assert_eq!(rig.t.wait(&k.dev, at, SHORT).unwrap(), defer, "{sent:?}");
        if !defer {
            rig.signal_graphics(5);
            rig.submit(&p);
            rig.after(p, &[&other]);
            same(&rig.pool_read(rig.va(0), 64), &pattern(8, 64), "new");
            end(rig);
            continue;
        }
        assert_eq!(sent, [(at, BindWhat::Map)]);
        rig.submit(&p);
        let e = rig.after(p, &[&other]);
        rig.retire_through(e);
        same(&rig.pool_read(rig.va(0), 64), &pattern(7, 64), "old bytes");
        same(&rig.pool_read(rig.va(2), 64), &pattern(9, 64), "page 2");
        assert!(!is_free(&rig, old), "it shows at page 0");
        // Named: behind the reader.
        let (p, sent) = before(&rig, &reads, 5, 4);
        let at = p.binds_at.expect("now it goes");
        assert_eq!(sent, [(at, BindWhat::RemapWaits)]);
        assert!(!rig.t.wait(&k.dev, at, SHORT).unwrap(), "graphics 5 reads");
        rig.signal_graphics(5);
        rig.submit(&p);
        same(&rig.pool_read(rig.va(0), 64), &pattern(8, 64), "new bytes");
        assert!(!is_free(&rig, old), "until this release is done");
        let e = rig.after(p, &[&reads]);
        rig.retire_through(e);
        assert!(is_free(&rig, old));
        end(rig);
    }
}

/// One release replaces 40 pages, one of which graphics still reads: the others
/// land while it does.
#[test]
fn vk_gpu_pages_without_readers_land_ahead_of_one_that_waits() {
    let Some(k) = Kit::for_test() else { return };
    if !unmap_stamp_on() || !sparse_hold_on() {
        return;
    }
    const N: u64 = 40;
    for (slot, split) in [(65, true), (66, false)] {
        let rig = rig(k, slot);
        lock_pool(&rig.pool).set_split_wait(split);
        for i in 0..N {
            rig.page_at(2 * i, i as u32, 7);
        }
        let l = list(&[Range::new(rig.va(0), 2 * N * PAGE)], u64::MAX);
        let e = rig.release(&[&l]).epoch;
        rig.retire_through(e);
        let reads = list(&[page(&rig, 6)], u64::MAX);
        rig.rel.stamp_given(0, 5, None, &[&reads], [5, 0]);
        for i in 0..N {
            rig.page_at(2 * i, (N + i) as u32, 8);
        }
        let (p, sent) = before(&rig, &l, 5, 4);
        let what: Vec<BindWhat> = sent.iter().map(|s| s.1).collect();
        let waits = BindWhat::RemapWaits;
        if split {
            assert_eq!(what, [BindWhat::Remap, waits]);
            assert!(rig.t.wait(&k.dev, sent[0].0, SECOND).unwrap(), "first");
        } else {
            assert_eq!(what, [waits]);
        }
        let last = sent.last().unwrap().0;
        assert_eq!(p.binds_at, Some(last), "the release needs both");
        assert!(!rig.t.wait(&k.dev, last, SHORT).unwrap());
        same(&rig.pool_read(rig.va(6), 64), &pattern(7, 64), "read still");
        rig.signal_graphics(5);
        rig.submit(&p);
        for i in 0..N {
            let got = rig.pool_read(rig.va(2 * i), 64);
            same(&got, &pattern(8, 64), &format!("page {i}"));
        }
        rig.after(p, &[&l]);
        end(rig);
    }
}

/// Pages mapped, unmapped, aliased and dropped at random under narrow, broad and
/// weak names and descriptors, with graphics up to 3 batches behind: whatever a
/// release reaches shows the title's bytes, however its binds went.
#[test]
fn vk_gpu_random_remaps_always_show_the_titles_bytes() {
    let Some(k) = Kit::for_test() else { return };
    if !unmap_stamp_on() || !sparse_hold_on() {
        return;
    }
    const VAS: u64 = 48;
    let (mut put_off, mut two) = (0, 0);
    for (slot, on) in [(67, true), (68, false)] {
        let rig = rig(k, slot);
        lock_pool(&rig.pool).set_defer(on);
        lock_pool(&rig.pool).set_split_wait(on);
        let mut x = 0x2545_F491_4F6C_DD1Du64 + slot;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 9) % n
        };
        let sect = |n: u64| PhysPage {
            section: SectionId(9500 + n as u32),
            page: 0,
        };
        let mut seeds = [0u8; 40];
        let (mut given, mut done) = (0u64, 0u64);
        let mut held: Vec<(Prepared, Recorded, u64)> = Vec::new();
        let mut pin: Option<Range> = None;
        for frame in 0..240u64 {
            for _ in 0..rnd(24) {
                let (v, n) = (rnd(VAS), rnd(40));
                match rnd(8) {
                    0..=5 => {
                        if seeds[n as usize] == 0 {
                            let s = 1 + rnd(250) as u8;
                            seeds[n as usize] = s;
                            rig.bytes.put(sect(n), pattern(s, PAGE as usize));
                        }
                        rig.engine.map(rig.va(v), sect(n));
                    }
                    6 => _ = rig.engine.unmap(rig.va(v)),
                    _ => {
                        rig.engine.drop_section(sect(n).section);
                        seeds[n as usize] = 0;
                    }
                }
            }
            if rnd(8) == 0 {
                if let Some(r) = pin.take() {
                    rig.engine.unpin(r);
                }
                let r = page(&rig, rnd(VAS));
                rig.engine.pin(r);
                pin = Some(r);
            }
            let mut named: Vec<Range> = (0..rnd(5)).map(|_| page(&rig, rnd(VAS))).collect();
            let tail = |v: u64| Range::new(rig.va(v), (512 - v) * PAGE);
            if rnd(5) == 0 {
                named.push(tail(rnd(VAS)));
            }
            let mut l = list(&named, 16 << 20);
            if rnd(5) == 0 {
                l.named_weak = vec![tail(rnd(VAS))];
            }
            let (p, sent) = before(&rig, &l, given, done);
            put_off += lock_pool(&rig.pool).put_off().len();
            two += usize::from(sent.iter().filter(|s| s.1 != BindWhat::Held).count() == 2);
            // Its binds may wait for all that was given: let that end.
            done = given;
            if done > 0 {
                rig.signal_graphics(done);
            }
            for (p, l, v) in held.drain(..) {
                rig.after_at(p, &[&l], GpuEpoch([v, 0, 0]), GpuEpoch([v, 0, 0]));
            }
            rig.submit(&p);
            let reach = (l.named.iter().chain(&l.named_weak).chain(&pin))
                .flat_map(|r| (0..VAS).filter(|&v| r.start < rig.va(v + 1) && rig.va(v) < r.end));
            let reach: std::collections::BTreeSet<u64> = reach.collect();
            for v in reach {
                if let Some(f) = rig.engine.pages.phys_at(rig.va(v))
                    && rig.engine.pages.backing(f).is_some()
                {
                    let n = f.section.0 as usize - 9500;
                    let want = pattern(seeds[n], 64);
                    same(
                        &rig.pool_read(rig.va(v), 64),
                        &want,
                        &format!("frame {frame}, page {v}"),
                    );
                }
            }
            given += 1;
            rig.rel.stamp_given(0, given, Some(&p), &[&l], [given, 0]);
            held.push((p, l, given));
            rig.retire_through(GpuEpoch([done, 0, 0]));
        }
        rig.signal_graphics(given);
        for (p, l, v) in held {
            rig.after_at(p, &[&l], GpuEpoch([v, 0, 0]), GpuEpoch([v, 0, 0]));
        }
        if let Some(r) = pin {
            rig.engine.unpin(r);
        }
        end(rig);
    }
    assert!(put_off > 100, "{put_off} put off, {two} split");
}

/// The title replaces a page in the tail of a root SRV that graphics reads. If
/// the view's buffer is not known the length is our guess, and the bind lands
/// while graphics runs; if it is, the bind waits, as it does for a page at the
/// unknown view's start. Every page of the view is backed and shows the title's
/// bytes in all three, and the old backing is freed once graphics is done, not
/// before.
#[test]
fn vk_gpu_p99_a_replaced_page_waits_only_for_a_view_whose_length_is_known() {
    let Some(k) = Kit::for_test() else { return };
    if !unmap_stamp_on() || !sparse_hold_on() {
        return;
    }
    /// 4 MiB, as the frontend's guess.
    const N: u64 = 64;
    for (slot, known, at, waits) in [
        (76, false, 40, false),
        (77, true, 40, true),
        (78, false, 0, true),
    ] {
        let rig = rig(k, slot);
        for i in 0..N {
            rig.page_at(i, i as u32, 7);
        }
        let gone = PhysPage {
            section: SectionId(9400 + slot as u32),
            page: 0,
        };
        rig.bytes.put(gone, pattern(9, PAGE as usize));
        rig.engine.map(rig.va(at), gone);
        let view = [Range::new(rig.va(0), N * PAGE)];
        let mut reads = recorded(&view, &[]);
        if !known {
            let mut none = Vec::new();
            reads.named_exact = strong::narrow_unknown(&mut none, &view, 16 << 20, PAGE);
            assert_eq!(none, view);
            assert_eq!(reads.named_exact, Some(vec![Range::new(rig.va(0), PAGE)]));
        }
        let e = rig.release(&[&reads]).epoch;
        rig.retire_through(e);
        for i in 0..N {
            let want = pattern(if i == at { 9 } else { 7 }, 64);
            same(&rig.pool_read(rig.va(i), 64), &want, "backed and pushed");
        }
        let old = rig.engine.pages.backing(gone).expect("backed");
        // Graphics 5 runs, and the title takes the page away.
        rig.rel.stamp_given(0, 5, None, &[&reads], [5, 0]);
        rig.engine.unmap(rig.va(at));
        rig.engine.drop_section(gone.section);
        rig.page_at(at, 100, 8);
        let (p, sent) = before(&rig, &reads, 5, 0);
        let bind = p.binds_at.expect("the new page is bound");
        let landed = rig.t.wait(&k.dev, bind, SHORT).unwrap();
        assert_eq!(landed, !waits, "slot {slot}: {sent:?}");
        let what = if waits {
            BindWhat::RemapWaits
        } else {
            BindWhat::Remap
        };
        assert_eq!(sent, [(bind, what)], "slot {slot}");
        if waits {
            rig.signal_graphics(5);
        }
        rig.submit(&p);
        same(&rig.pool_read(rig.va(at), 64), &pattern(8, 64), "new page");
        let done = GpuEpoch([6, 0, 0]);
        rig.after_at(p, &[&reads], done, done);
        for v in 1..6 {
            rig.retire_through(GpuEpoch([v, 0, 0]));
            assert!(!is_free(&rig, old), "graphics is at {v}");
        }
        rig.retire_through(done);
        assert!(is_free(&rig, old), "nothing can read it");
        if !waits {
            rig.signal_graphics(5);
        }
        end(rig);
    }
}
