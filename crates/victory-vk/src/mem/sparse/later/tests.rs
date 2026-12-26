use std::collections::{BTreeMap, BTreeSet};

use ash::vk::{self, Handle};
use victory_mem::{PageTable, PhysPage, SectionId};

use super::super::tests::cpu_pool;
use super::super::{BindCall, BindWhat, block_pages};
use super::*;
use crate::mem::release::TransferSlot;
use crate::mem::sparse::hold::{Change, Hold, Lanes};

const NO_PIN: &dyn Fn(u64) -> bool = &|_| false;

fn bk(i: u32) -> Backing {
    Backing {
        block: i / block_pages(),
        page: i % block_pages(),
    }
}

fn to(page: u64, b: Option<u32>) -> Bind {
    Bind {
        va: POOL_BASE + page * PAGE,
        to: b.map(bk),
    }
}

fn at(page: u64) -> Range {
    Range::new(POOL_BASE + page * PAGE, 0x40)
}

fn pool() -> SparsePool {
    let mut p = cpu_pool();
    p.blocks = (1..=8)
        .map(|i| Some(vk::DeviceMemory::from_raw(i)))
        .collect();
    p.zero = vk::DeviceMemory::from_raw(99);
    p.hold = Hold::new(true);
    p.hold.later.on = true;
    p.hold.later.split = true;
    p
}

fn done(p: &mut SparsePool, g: u64, binds_done: u64) {
    p.note_lanes(Lanes {
        done: [g, 0],
        binds_done,
        ..Lanes::default()
    });
}

/// What `MemRelease::flush_binds` does without a driver, but for the drain: the
/// calls, from bind value `*value` on, and the value that the batch waits for.
fn flush(p: &mut SparsePool, value: &mut u64, handed: u64, names: Names) -> (Vec<BindCall>, u64) {
    p.prune();
    let (mut at, mut calls) = (p.flight_wait(names), Vec::new());
    if p.pending() {
        assert!(!p.alone());
        p.split_waiting(NO_PIN);
        calls.push(send(p, value, handed));
        if p.take_second() {
            calls.push(send(p, value, handed));
        }
        at = *value;
        p.rode(at);
    }
    (calls, at)
}

fn send(p: &mut SparsePool, value: &mut u64, handed: u64) -> BindCall {
    *value += 1;
    let null = vk::Semaphore::null();
    let slot = TransferSlot {
        queue: vk::Queue::null(),
        semaphore: null,
        value: *value,
        prev: 0,
        readers: [(null, handed), (null, 0)],
        done: p.hold.lanes.done,
        items: Some(null),
    };
    let w = p.remap_waits([handed, 0], slot.done, None, &|_, _| 0);
    assert_eq!(w.full, None);
    p.prepare_flush(&slot, Some(w.wait))
}

fn strong(r: &[Range]) -> Names<'_> {
    r.into()
}

#[test]
fn vk_cpu_a_bind_waits_here_until_a_release_reaches_its_address() {
    if !sparse_hold_on() {
        return;
    }
    let none = Names::default();
    let one = [at(1)];
    let wide = [Range::new(POOL_BASE, 1 << 30)];
    let ways: [(&str, Names, Vec<u64>, Vec<Range>); 5] = [
        ("strong", strong(&one), vec![], vec![]),
        ("broad", Names { all: &wide, ..none }, vec![], vec![]),
        (
            "weak",
            Names {
                weak: &wide,
                ..none
            },
            vec![],
            vec![],
        ),
        ("pinned", none, vec![POOL_BASE + PAGE], vec![]),
        ("unpinned", none, vec![], vec![at(1)]),
    ];
    for (what, names, pins, unpinned) in ways {
        let mut p = pool();
        let mut value = 0;
        // Backing 3 shows at pages 1 and 2; graphics 5 reads page 1.
        p.bind_release(&[to(1, Some(3)), to(2, Some(4))], &[], &[], NO_PIN, 1);
        assert_eq!(flush(&mut p, &mut value, 0, none).0.len(), 1);
        p.stamp(0, 5, PAGE, PAGE);
        // The title maps 4 over it; only page 9 is needed.
        let c = [Change {
            va: POOL_BASE + PAGE,
            mapped: true,
            pinned: false,
        }];
        p.note_reach(std::iter::empty(), &[]);
        let need = [at(9)];
        p.bind_release(
            &[to(1, Some(4)), to(9, Some(9))],
            &c,
            strong(&need),
            NO_PIN,
            2,
        );
        let (calls, _) = flush(&mut p, &mut value, 5, strong(&need));
        let sent: Vec<BindWhat> = calls.iter().map(BindCall::what).collect();
        assert_eq!(sent, [BindWhat::Map], "{what}: page 9 alone, no wait");
        assert_eq!(p.put_off(), [PAGE]);
        // The card shows 3 there: not free. And 4 has its other address.
        assert_eq!(p.settle_free(vec![bk(3)]), []);
        assert_eq!(p.target(bk(4)), Some(2 * PAGE));
        // Nothing reaches it: nothing is sent.
        p.note_reach(std::iter::empty(), &[]);
        p.bind_release(&[], &[], none, NO_PIN, 3);
        assert_eq!(flush(&mut p, &mut value, 5, none).0.len(), 0);
        // Reached: with its wait, and the release waits for it.
        p.note_reach(pins.into_iter(), &unpinned);
        p.bind_release(&[], &[], names, NO_PIN, 4);
        let (calls, waits) = flush(&mut p, &mut value, 5, names);
        assert_eq!(calls.len(), 1, "{what}");
        assert_eq!((calls[0].what(), waits), (BindWhat::RemapWaits, value));
        assert!(p.put_off().is_empty());
        assert_eq!(p.settle_free(vec![]), [bk(3)], "{what}");
    }
}

#[test]
fn vk_cpu_a_page_that_rode_is_waited_for_until_it_lands() {
    if !sparse_hold_on() {
        return;
    }
    let mut p = pool();
    let mut value = 0;
    let need = [at(9)];
    p.note_reach(std::iter::empty(), &[]);
    // Page 1 is not needed and waits for nothing: with page 9's flush.
    p.bind_release(
        &[to(1, Some(3)), to(9, Some(9))],
        &[],
        strong(&need),
        NO_PIN,
        1,
    );
    assert_eq!(flush(&mut p, &mut value, 0, strong(&need)).1, 1);
    // (On the other queue, say.) Not for one that reaches page 9: as ever.
    let (one, five) = ([at(1)], [at(5)]);
    for (names, pins, want) in [
        (strong(&one), vec![], 1),
        (strong(&five), vec![], 0),
        (Names::default(), vec![POOL_BASE + PAGE], 1),
    ] {
        p.note_reach(pins.into_iter(), &[]);
        p.bind_release(&[], &[], names, NO_PIN, 1);
        assert_eq!(flush(&mut p, &mut value, 0, names).1, want);
    }
    done(&mut p, 0, 1);
    p.note_reach(std::iter::empty(), &[]);
    p.bind_release(&[], &[], strong(&[at(1)]), NO_PIN, 2);
    assert_eq!(
        flush(&mut p, &mut value, 0, strong(&[at(1)])).1,
        0,
        "landed"
    );
}

#[test]
fn vk_cpu_binds_that_nothing_reaches_share_a_flush() {
    if !sparse_hold_on() {
        return;
    }
    let mut p = pool();
    let mut value = 0;
    let none = Names::default();
    for f in 1..=AGE {
        p.note_reach(std::iter::empty(), &[]);
        p.bind_release(&[to(u64::from(2 * f), Some(f))], &[], none, NO_PIN, f);
        if f == 1 {
            // (Fresh, with no other address: this one goes at once.)
            assert!(p.pending());
        }
        flush(&mut p, &mut value, 0, none);
    }
    // Backings without an address of their own cannot be put off.
    assert_eq!(value, u64::from(AGE));
    // More addresses of theirs can.
    for f in 1..=AGE {
        p.note_reach(std::iter::empty(), &[]);
        let page = 500 + u64::from(2 * f);
        p.bind_release(&[to(page, Some(f))], &[], none, NO_PIN, 100 + f);
        assert_eq!(flush(&mut p, &mut value, 0, none).0.len(), 0, "{f}");
    }
    p.note_reach(std::iter::empty(), &[]);
    p.bind_release(&[], &[], none, NO_PIN, 101 + AGE);
    let (calls, _) = flush(&mut p, &mut value, 0, none);
    assert_eq!((calls.len(), calls[0].runs()), (1, AGE as usize), "in one");
    // Switched off, each goes with its release.
    p.set_defer(false);
    p.note_reach(std::iter::empty(), &[]);
    p.bind_release(&[to(900, Some(1))], &[], none, NO_PIN, 200);
    assert_eq!(flush(&mut p, &mut value, 0, none).0.len(), 1);
}

#[test]
fn vk_cpu_a_long_flush_is_split_at_its_waits() {
    if !sparse_hold_on() {
        return;
    }
    for (n, split, want) in [
        (SPLIT_RUNS as u64, true, vec![SPLIT_RUNS, 1]),
        (SPLIT_RUNS as u64 - 1, true, vec![SPLIT_RUNS]),
        (SPLIT_RUNS as u64, false, vec![SPLIT_RUNS + 1]),
    ] {
        let mut p = pool();
        p.set_split_wait(split);
        let mut value = 0;
        let none = Names::default();
        let old: Vec<Bind> = (0..=n).map(|i| to(2 * i, Some(i as u32))).collect();
        p.bind_release(&old, &[], &[], NO_PIN, 1);
        flush(&mut p, &mut value, 0, none);
        // Page 0 is read still. All are replaced, and needed.
        p.stamp(0, 5, 0, PAGE);
        let new: Vec<Bind> = (0..=n).map(|i| to(2 * i, Some(100 + i as u32))).collect();
        p.bind_release(&new, &[], &[], NO_PIN, 2);
        let (calls, waits) = flush(&mut p, &mut value, 5, none);
        let runs: Vec<usize> = calls.iter().map(BindCall::runs).collect();
        assert_eq!(runs, want);
        assert_eq!(waits, value, "for the last of them");
        let last = calls.len() - 1;
        for (i, c) in calls.iter().enumerate() {
            let waits = c.what() == BindWhat::RemapWaits;
            assert_eq!(waits, i == last);
            assert_eq!(c.n, usize::from(waits));
        }
        assert_eq!(calls[last].binds[0].resource_offset, 0);
        assert_eq!(calls[last].wait_values[0], 5);
        assert!(!p.pending() && !p.take_second());
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }
}

/// What the card shows, bind value by bind value.
#[derive(Default)]
struct Card {
    /// By page: the binds made there, in order.
    log: BTreeMap<u64, Vec<(u64, Option<Backing>)>>,
}

impl Card {
    fn send(&mut self, p: &SparsePool, c: &BindCall) {
        for b in &c.binds {
            for i in 0..b.size / PAGE {
                let page = (b.memory_offset / PAGE + i) as u32;
                let to = (b.memory != p.zero).then(|| Backing {
                    block: b.memory.as_raw() as u32 - 1,
                    page,
                });
                let log = self.log.entry(b.resource_offset + i * PAGE).or_default();
                log.push((c.value(), to));
            }
        }
    }

    /// What page `off` shows once the binds up to `value` have landed.
    fn shows(&self, off: u64, value: u64) -> Option<Backing> {
        let log = self.log.get(&off)?;
        log.iter().rev().find(|e| e.0 <= value).and_then(|e| e.1)
    }
}

/// The page table's own binds, at random, against a card kept by hand. After
/// each release:
/// - what its lists reach shows what the title mapped there;
/// - every backing has an address to copy through, and it shows it;
/// - a bind that takes a page away waits for all that may read it;
/// - no backing is free that an address shows.
#[test]
fn vk_cpu_random_remaps_show_what_the_title_mapped() {
    if !sparse_hold_on() {
        return;
    }
    let mut seen = [0u64; 5];
    for seed in 1..=12u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        model(&mut rng, seed % 4 != 0, seed % 3 != 0, &mut seen);
    }
    assert!(seen.iter().all(|&n| n > 20), "{seen:?}");
}

fn model(rng: &mut Rng, defer: bool, split: bool, seen: &mut [u64; 5]) {
    const VAS: u64 = 96;
    const PHYS: u64 = 64;
    let table = PageTable::new(Range::new(POOL_BASE, POOL_BASE + POOL_SIZE));
    table.set_map_log(true);
    let mut p = pool();
    p.set_defer(defer);
    p.set_split_wait(split);
    if rng.next(2) == 0 {
        // Drains by age: many of them.
        p.set_hold_batch(0);
    }
    let mut card = Card::default();
    let mut free: Vec<Backing> = (0..8 * block_pages()).rev().map(bk).collect();
    // Each batch's epoch is its graphics value; backings by when they retire.
    let mut retire: Vec<(u64, Vec<Backing>)> = Vec::new();
    let mut live: FxHashMap<Backing, PhysPage> = FxHashMap::default();
    let (mut value, mut waited, mut landed, mut batch, mut done_g) = (0u64, 0u64, 0u64, 0u64, 0u64);
    // By page: the last batch that read it exactly, and by any name, while the
    // title had the mapping it has or had last.
    let mut exact: BTreeMap<u64, u64> = BTreeMap::new();
    let mut any: BTreeMap<u64, u64> = BTreeMap::new();
    let mut gone: BTreeSet<u64> = BTreeSet::new();
    let mut pins: Vec<Range> = Vec::new();
    let phys = |i: u64| PhysPage {
        section: SectionId(i as u32),
        page: 0,
    };
    for frame in 1..=400u32 {
        done_g = done_g.max(batch.saturating_sub(rng.next(5)));
        landed = (landed.max(waited.min(value)))
            .max(value.saturating_sub(rng.next(3)))
            .min(value);
        retire.retain(|(e, b)| {
            let past = *e <= done_g;
            if past {
                free.extend(b);
            }
            !past
        });
        // The title maps, unmaps and frees.
        let mut freed = Vec::new();
        for _ in 0..rng.next(90) {
            let (v, f) = (rng.next(VAS), phys(rng.next(PHYS)));
            match rng.next(12) {
                0..=7 => _ = table.map(POOL_BASE + v * PAGE, f),
                8..=9 => _ = table.unmap(POOL_BASE + v * PAGE),
                10 => freed.extend(table.drop_section(f.section)),
                _ => freed.extend(table.clear_backing(&[f])),
            }
        }
        let mut unpinned = Vec::new();
        if rng.next(4) == 0 {
            let r = at(rng.next(VAS));
            table.pin(r);
            pins.push(r);
        }
        if pins.len() > 4 {
            let r = pins.remove(0);
            table.unpin(r);
            unpinned.push(r);
        }
        // The release: what its lists name, and backings for it.
        let page_of = |r: &Range| (r.start - POOL_BASE) / PAGE;
        let narrow: Vec<Range> = (0..rng.next(6)).map(|_| at(rng.next(VAS))).collect();
        let wide = |on: bool, rng: &mut Rng| -> Vec<Range> {
            let from = rng.next(VAS);
            let r = Range::new(POOL_BASE + from * PAGE, (VAS - from) * PAGE);
            if on { vec![r] } else { vec![] }
        };
        let broad = wide(rng.next(4) == 0, rng);
        let weak = wide(rng.next(4) == 0, rng);
        let all: Vec<Range> = narrow.iter().chain(&broad).copied().collect();
        let reach: BTreeSet<u64> = (all.iter().chain(&weak).chain(&pins).chain(&unpinned))
            .flat_map(|r| page_of(r)..(r.end - POOL_BASE).div_ceil(PAGE))
            .collect();
        for &v in &reach {
            if let Some(f) = table.phys_at(POOL_BASE + v * PAGE)
                && table.backing(f).is_none()
                && let Some(b) = free.pop()
            {
                assert!(table.set_backing(f, b));
                live.insert(b, f);
            }
        }
        for (_, b) in &freed {
            live.remove(b);
        }
        let binds = table.take_binds();
        let changes: Vec<Change> = (table.take_map_log().into_iter())
            .map(|(va, mapped)| Change {
                va,
                mapped,
                pinned: table.pinned(va),
            })
            .collect();
        for c in &changes {
            let v = (c.va - POOL_BASE) / PAGE;
            // (Mapped back in one go: the page's readers are what they were.)
            gone.insert(v);
        }
        p.note_lanes(Lanes {
            done: [done_g, 0],
            binds_done: landed,
            ..Lanes::default()
        });
        let handed = p.handed();
        for r in &unpinned {
            p.stamp_weak(0, handed[0], r.start - POOL_BASE, PAGE);
        }
        let names = Names {
            all: &all,
            exact: &narrow,
            weak: &weak,
        };
        let asked = p.reach_asks().unwrap_or_default();
        let pinned: PageSet = (asked.into_iter())
            .chain(binds.iter().map(|b| b.va))
            .filter(|&va| table.pinned(va))
            .collect();
        p.note_reach(pinned.iter().copied(), &unpinned);
        let is_pinned = |va: u64| pinned.contains(&va);
        p.bind_release(&binds, &changes, names, &is_pinned, frame);
        seen[0] += p.put_off().len() as u64;
        seen[1] += p.hold.later.anchors.len() as u64;
        let (mut calls, waits) = flush(&mut p, &mut value, batch, names);
        seen[2] += u64::from(calls.len() == 2);
        waited = waited.max(waits);
        if p.queue_held(!calls.is_empty()) {
            p.prune();
            calls.push(send(&mut p, &mut value, batch));
            seen[3] += 1;
        }
        batch += 1;
        for c in &calls {
            let wait = c.wait_values[..c.n].iter().copied().max().unwrap_or(0);
            for b in &c.binds {
                for off in (b.resource_offset..b.resource_offset + b.size).step_by(PAGE as usize) {
                    let v = off / PAGE;
                    if off >= POOL_SIZE || card.shows(off, u64::MAX).is_none() {
                        continue;
                    }
                    let by = if gone.contains(&v) { &exact } else { &any };
                    let need = by.get(&v).copied().unwrap_or(0);
                    assert!(
                        need <= done_g.max(wait),
                        "frame {frame}: page {v} read by {need}, done {done_g}, waits for {wait}"
                    );
                }
            }
            card.send(&p, c);
        }
        for &v in &reach {
            let want = table
                .phys_at(POOL_BASE + v * PAGE)
                .and_then(|f| table.backing(f));
            if let Some(want) = want {
                let got = card.shows(v * PAGE, waited);
                assert_eq!(got, Some(want), "frame {frame}: page {v}");
                seen[4] += 1;
            }
        }
        for &b in live.keys() {
            let o = p.target(b).expect("an address to copy through");
            assert_eq!(card.shows(o, waited), Some(b), "frame {frame}: {b:?}");
            // (And for a copy-back before the next release.)
            assert_eq!(card.shows(o, value), Some(b), "frame {frame}: {b:?}");
        }
        // The batch is given to the card.
        p.note_handed([batch, 0]);
        for (ranges, kind) in [(&weak, 0), (&all, 1), (&narrow, 2)] {
            for r in ranges {
                let (off, len) = (r.start - POOL_BASE, r.end - r.start);
                match kind {
                    0 => p.stamp_weak(0, batch, off, len),
                    1 => p.stamp_broad(0, batch, off, len),
                    _ => p.stamp(0, batch, off, len),
                }
            }
        }
        for v in 0..VAS {
            let mapped = table.phys_at(POOL_BASE + v * PAGE).is_some();
            if mapped && reach.contains(&v) {
                // It reads the title's page of now, which is there.
                gone.remove(&v);
                any.insert(v, batch);
                exact.remove(&v);
            }
            if narrow.iter().any(|r| page_of(r) == v) {
                exact.insert(v, batch);
            }
        }
        // Its epoch frees what no address shows by then.
        let out = p.settle_free(freed.into_iter().map(|(_, b)| b).collect());
        let by = waited.max(landed);
        for &off in card.log.keys() {
            if let Some(b) = card.shows(off, by) {
                assert!(!out.contains(&b), "frame {frame}: {b:?} shows at {off:#x}");
            }
        }
        retire.push((batch, out));
    }
}
