//! What the title's faults, the texture re-arms and the kernel's writes cost
//! under the guard table's lock, with thousands of guarded textures as a drive
//! has: `#[ignore]`d. By name in a release test build:
//! `watch_bench_ --ignored --nocapture --test-threads=1`.

use super::*;
use crate::{ArenaId, Home, Kind, SectionId};
use std::time::Instant;

const BASE: u64 = 1 << 34;
/// Textures, and the 64 KiB pages of each.
const TEX: u32 = 1000;
const EACH: u32 = 16;

struct NoOs;
impl Protector for NoOs {
    fn protect(&self, _: &[GuardOp]) {}
}

fn pg(n: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1 + n % 8),
        page: n / 8,
    }
}

/// Every texture guarded, each over pages of its own.
fn guarded() -> Engine {
    let all = Range::new(BASE, u64::from(TEX * EACH) * PAGE);
    let e = Engine::new(all);
    e.edit_ranges(|t| {
        let home = Home {
            class: Class::Section,
            kind: Kind::CardOnly,
            arena: ArenaId(1),
            offset: 0,
        };
        t.insert(all, home).unwrap();
    });
    e.set_protector(Box::new(NoOs));
    for n in 0..TEX * EACH {
        e.map(BASE + u64::from(n) * PAGE, pg(n));
    }
    for t in 0..TEX {
        let at = BASE + u64::from(t * EACH) * PAGE;
        let r = Range::new(at, u64::from(EACH) * PAGE);
        assert!(e.guard_texture_source(TextureId(t + 1), &[r]));
    }
    e
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// One thread: a store fault, a re-arm of the texture, a 4 MiB read's hold.
#[test]
#[ignore]
fn watch_bench_alone() {
    let e = guarded();
    let (mut fault, mut rearm, mut kernel) = (vec![], vec![], vec![]);
    for round in 0..60u32 {
        let texs: Vec<u32> = (0..250).map(|i| (i * 4 + round) % TEX).collect();
        let t = Instant::now();
        for &x in &texs {
            let hit = e.on_touch(pg(x * EACH + round % EACH), 0x3000, true);
            std::hint::black_box(&hit);
        }
        fault.push(t.elapsed().as_nanos() as f64 / texs.len() as f64);
        let ids: Vec<TextureId> = texs.iter().map(|&x| TextureId(x + 1)).collect();
        // Past the units' rest, so that they are armed again.
        std::thread::sleep(std::time::Duration::from_millis(12));
        let t = Instant::now();
        for id in &ids {
            e.rearm_texture_source(*id);
        }
        rearm.push(t.elapsed().as_nanos() as f64 / texs.len() as f64);
        let at = BASE + u64::from(round * 7 % TEX * EACH) * PAGE;
        let t = Instant::now();
        let w = e.kernel_will_write(Range::new(at, 4 << 20));
        e.kernel_wrote(w);
        kernel.push(t.elapsed().as_nanos() as f64 / 1e3);
        let _ = e.begin_submission(round + 1, &[]);
    }
    println!(
        "fault {:.0} ns, re-arm {:.0} ns, 4 MiB kernel write {:.1} us",
        median(fault),
        median(rearm),
        median(kernel)
    );
}

/// Four threads that fault and one that re-arms what they opened, for a second,
/// all at the table's one lock.
#[test]
#[ignore]
fn watch_bench_contended() {
    let e = guarded();
    let stop = std::sync::atomic::AtomicBool::new(false);
    let faults = std::sync::atomic::AtomicU64::new(0);
    let gate = std::sync::Barrier::new(5);
    let mut us = vec![];
    std::thread::scope(|s| {
        for k in 0..4u32 {
            let (e, stop, faults, gate) = (&e, &stop, &faults, &gate);
            s.spawn(move || {
                gate.wait();
                let mut i = k;
                while !stop.load(Ordering::Relaxed) {
                    e.on_touch(pg(i * 37 % (TEX * EACH)), i % 16 * 4096, true);
                    faults.fetch_add(1, Ordering::Relaxed);
                    i = i.wrapping_add(4);
                }
            });
        }
        gate.wait();
        let began = Instant::now();
        let mut round = 0;
        while began.elapsed().as_millis() < 1000 {
            let ids: Vec<TextureId> = (0..100)
                .map(|i| TextureId((i * 10 + round) % TEX + 1))
                .collect();
            let t = Instant::now();
            e.rearm_texture_sources(&ids);
            us.push(t.elapsed().as_nanos() as f64 / 1e3);
            round += 1;
            if round % 20 == 0 {
                let _ = e.begin_submission(round, &[]);
            }
        }
        stop.store(true, Ordering::Relaxed);
    });
    println!(
        "4 threads: {} faults a ms, {:.1} us a re-arm of 100 textures",
        faults.into_inner() / 1000,
        median(us)
    );
}

/// A view of 256 pages taken away and shown again (with a guard over it).
#[test]
#[ignore]
fn watch_bench_remap() {
    let e = guarded();
    let (mut unmap, mut map) = (vec![], vec![]);
    for round in 0..200u32 {
        let first = round * 48 % (TEX * EACH - 256);
        let maps: Vec<(u64, PhysPage)> = (first..first + 256)
            .map(|n| (BASE + u64::from(n) * PAGE, pg(n)))
            .collect();
        let vas: Vec<u64> = maps.iter().map(|m| m.0).collect();
        let t = Instant::now();
        e.unmap_many(&vas);
        unmap.push(t.elapsed().as_nanos() as f64 / 1e3);
        let t = Instant::now();
        assert!(e.map_many(&maps).iter().all(|&took| took));
        map.push(t.elapsed().as_nanos() as f64 / 1e3);
    }
    println!(
        "256 pages: unmap {:.1} us, map {:.1} us",
        median(unmap),
        median(map)
    );
}

/// What raising and lowering a thread below the ceiling costs these calls: the
/// raises of one call each.
#[test]
fn a_low_thread_is_raised_once_a_call() {
    crate::ceiling::tests::on_thread(true, raised_once_a_call);
}

fn raised_once_a_call() {
    let raises = |e: &Engine, f: &dyn Fn(&Engine)| {
        crate::ceiling::raises_of_this_thread();
        f(e);
        crate::ceiling::raises_of_this_thread()
    };
    let e = guarded();
    let r = Range::new(BASE, u64::from(EACH) * PAGE);
    let fault = |e: &Engine| {
        e.on_touch(pg(3), 0x3000, true);
    };
    assert_eq!(raises(&e, &fault), 1);
    assert_eq!(raises(&e, &|e| e.rearm_texture_sources(&[TextureId(1)])), 1);
    assert_eq!(
        raises(&e, &|e| {
            e.guard_texture_source(TextureId(1), &[r]);
        }),
        1
    );
    let w = e.watch_cpu(r);
    fault(&e);
    // Its look for hot units, the chunks, its end (whatever the chunks).
    let n = raises(&e, &|e| e.take_cpu_writes(w, &mut Vec::new()));
    assert_eq!(n, 3);
}
