use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::super::extent_snap::Snap;
use super::*;

fn random(seed: u64) -> impl FnMut() -> u64 {
    let mut x = seed;
    move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }
}

/// The table and the flat copy of the same buffers, after each of many random
/// changes: the same answers, and ranges that hold for all their addresses.
#[test]
fn cow_answers_as_the_flat_copy_through_random_changes() {
    let mut rnd = random(0x9e37_79b9_7f4a_7c15);
    for space in [0x1_0000u64, 0x100_0000, 0x1_0000_0000] {
        let (mut table, mut map) = (Table::default(), BTreeMap::new());
        for n in 0..3_000u64 {
            // Grows to some 700 buffers, then shrinks to none.
            let grow = if n < 1_500 { 75 } else { 20 };
            if rnd() % 100 < grow || map.is_empty() {
                let start = rnd() % space / 16 * 16;
                let len = match rnd() % 4 {
                    0 => 0,
                    1 => rnd() % 0x100,
                    2 => rnd() % 0x1_0000,
                    _ => rnd() % space,
                };
                let key = (start, (rnd() % 4) as usize);
                map.insert(key, start + len);
                table = table.with(n, key, start + len);
            } else {
                let i = (rnd() % map.len() as u64) as usize;
                let key = *map.keys().nth(i).unwrap();
                map.remove(&key);
                table = table.without(n, key);
            }
            assert_eq!(table.count, n);
            let held: Vec<_> = table
                .pieces
                .iter()
                .flat_map(|p| p.iter().map(|b| (b.key, b.end)))
                .collect();
            assert!(held.iter().copied().eq(map.iter().map(|(k, e)| (*k, *e))));
            assert!(table.pieces.iter().all(|p| (1..=MOST).contains(&p.len())));
            let snap = Snap::build(n, map.iter().map(|(k, &end)| (k.0, end)));
            for _ in 0..12 {
                let a = rnd() % (space + space / 8);
                let f = table.find(a);
                assert_eq!(f.extent, snap.find(a).extent, "{a:#x}");
                assert!(f.lo <= a && a < f.hi, "{a:#x} {f:x?}");
                for b in [f.lo, f.hi - 1, f.lo + (f.hi - f.lo) / 2] {
                    assert_eq!(snap.find(b).extent, f.extent, "{b:#x} in {f:x?}");
                }
            }
        }
        while let Some((key, _)) = map.pop_first() {
            table = table.without(0, key);
        }
        assert!(table.pieces.is_empty() && table.firsts.is_empty());
    }
}

/// Buffers that stay are found at every moment, and a thread sees its own
/// changes at once.
#[test]
fn cow_readers_beside_writers_see_whole_tables() {
    use crate::title_buffers::{extent, register, unregister};
    let base = 0x7ac0_0000_0000u64;
    for i in 0..500u64 {
        register(1, base + i * 0x1_0000, 0x8000);
    }
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for t in 0..4u64 {
            let stop = &stop;
            s.spawn(move || {
                let mut rnd = random(t + 1);
                while !stop.load(Relaxed) {
                    let at = base + rnd() % 500 * 0x1_0000;
                    assert_eq!(extent(at + 0x7fff), Some((at, 0x8000)));
                }
            });
        }
        let writers: Vec<_> = (0..2u64)
            .map(|w| {
                s.spawn(move || {
                    for i in 0..4_000u64 {
                        let at = base + (i % 500) * 0x1_0000 + 0x8000 + w * 0x4000;
                        register(2, at, 0x1000);
                        assert_eq!(extent(at + 0xfff), Some((at, 0x1000)));
                        unregister(2, at);
                        assert_eq!(extent(at + 0x800), None);
                    }
                })
            })
            .collect();
        let ok = writers.into_iter().all(|w| w.join().is_ok());
        stop.store(true, Relaxed);
        assert!(ok);
    });
    for i in 0..500u64 {
        unregister(1, base + i * 0x1_0000);
    }
}

/// Asks by recording threads while buffers come and go. Run alone:
/// `--release -- --ignored --nocapture bench_extent_cow`.
#[test]
#[ignore = "a benchmark"]
fn bench_extent_cow() {
    use crate::title_buffers::{extent_by, register, unregister};
    const BUFFERS: u64 = 8_000;
    let base = 0x7ad0_0000_0000u64;
    for i in 0..BUFFERS {
        register(1, base + i * 0x1_0000, 0x8000);
    }
    for threads in [1u64, 6, 8] {
        for cow in [false, true] {
            let (stop, changes) = (AtomicBool::new(false), AtomicU64::new(0));
            let (mut asks, mut slow_us, mut most) = (0u64, 0.0f64, Duration::ZERO);
            let from = Instant::now();
            std::thread::scope(|s| {
                let (stop, changes) = (&stop, &changes);
                // A streaming thread: 4 changes each 100 us.
                s.spawn(move || {
                    let mut i = 0;
                    while !stop.load(Relaxed) {
                        let at = base + (i % BUFFERS) * 0x1_0000 + 0x8000;
                        register(2, at, 0x1000);
                        register(3, at, 0x1000);
                        unregister(2, at);
                        unregister(3, at);
                        changes.fetch_add(4, Relaxed);
                        i += 1;
                        std::thread::sleep(Duration::from_micros(100));
                    }
                });
                let all: Vec<_> = (0..threads)
                    .map(|t| {
                        s.spawn(move || {
                            let mut rnd = random(t + 7);
                            let (mut n, mut slow, mut most) = (0u64, 0.0, Duration::ZERO);
                            while !stop.load(Relaxed) {
                                let a = base + rnd() % (BUFFERS * 0x1_0000);
                                let at = Instant::now();
                                std::hint::black_box(extent_by(a, cow));
                                let took = at.elapsed();
                                n += 1;
                                most = most.max(took);
                                if took > Duration::from_micros(5) {
                                    slow += took.as_secs_f64() * 1e6;
                                }
                            }
                            (n, slow, most)
                        })
                    })
                    .collect();
                std::thread::sleep(Duration::from_secs(2));
                stop.store(true, Relaxed);
                for t in all {
                    let (n, slow, m) = t.join().unwrap();
                    asks += n;
                    slow_us += slow;
                    most = most.max(m);
                }
            });
            let secs = from.elapsed().as_secs_f64();
            eprintln!(
                "cow={cow} threads={threads}: {:.0} ns an ask (clock included), {:.2} ms a second and thread in asks over 5 us, longest {most:?}, {:.0} changes/s",
                secs * 1e9 * threads as f64 / asks as f64,
                slow_us / 1000.0 / secs / threads as f64,
                changes.load(Relaxed) as f64 / secs,
            );
        }
    }
    let from = Instant::now();
    for i in 0..20_000u64 {
        let at = base + (i % BUFFERS) * 0x1_0000 + 0x8000;
        register(2, at, 0x1000);
        unregister(2, at);
    }
    eprintln!("a change of the table: {:?}", from.elapsed() / 40_000);
    for i in 0..BUFFERS {
        unregister(1, base + i * 0x1_0000);
    }
}
