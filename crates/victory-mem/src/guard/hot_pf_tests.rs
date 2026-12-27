//! H20 (`VICTORY_VK_HOT_PF`): the prefetching walks are the old ones
//! exactly, and their microbenchmarks (`#[ignore]`d; run by name in a
//! release test build: `h20_bench_ --ignored --nocapture --test-threads=1`).

use super::*;
use crate::SectionId;
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// A table of `total` write-guarded card pages (all units armed), spread
/// over 8 sections, of which `hot` (spread through them) have open hot
/// units (`mask` per page, hashed): the shape of the house/city tables
/// (hundreds of thousands of guarded pages, a few hundred hot).
fn table(total: u32, hot: u32, seed: u64, slab: bool) -> (GuardTable, Vec<PhysPage>) {
    let t = GuardTable::with_slab(slab);
    let mut r = Rng(seed);
    let mut hot_pages = Vec::new();
    {
        let mut inner = t.lock();
        let step = (total / hot.max(1)).max(1);
        for i in 0..total {
            let p = PhysPage {
                section: SectionId(1 + i % 8),
                page: i / 8,
            };
            let mut g = PageGuard::new(0);
            g.protect = Protect::WriteGuard;
            g.card = true;
            g.armed = ALL;
            if i % step == 0 && (hot_pages.len() as u32) < hot {
                // 1 to 5 runs of hot units a page (~3.3 units a run).
                let mut mask = 0u16;
                for _ in 0..1 + r.next() % 5 {
                    let first = (r.next() % 14) as u32;
                    let n = 1 + (r.next() % 3) as u32;
                    for u in first..(first + n).min(16) {
                        mask |= 1 << u;
                    }
                }
                g.armed = ALL & !mask;
                g.hot = mask;
                g.hashed = mask;
                for u in 0..N {
                    g.hashes[u] = r.next();
                    g.age[u] = 1000;
                }
                inner.c.hot_units += u64::from(mask.count_ones());
                inner.hot_pages.insert(p);
                hot_pages.push(p);
            }
            *inner.pages.get_or_insert_with(p, || PageGuard::new(0)) = g;
        }
    }
    hot_pages.sort_unstable();
    (t, hot_pages)
}

/// The hot runs of `pages` as the pre-judge hashes them: unchanged, but
/// every `change_every`-th run with a new hash.
fn prehashed(t: &GuardTable, pages: &[PhysPage], change_every: usize) -> Vec<Option<PrehashedRun>> {
    let inner = t.lock();
    let mut out = Vec::new();
    for &p in pages {
        let g = inner.pages.get(&p).unwrap();
        for_each_unit_run(g.hot & !g.armed, |first, n| {
            let mut hashes = [0u64; N];
            hashes[first as usize..(first + n) as usize]
                .copy_from_slice(&g.hashes[first as usize..(first + n) as usize]);
            if change_every != 0 && out.len() % change_every == 0 {
                hashes[first as usize] ^= 1;
            }
            out.push(Some(PrehashedRun {
                run: PhysRange {
                    page: p,
                    offset: first * UNIT,
                    len: n * UNIT,
                },
                first: first as u8,
                end: (first + n) as u8,
                partial: 0,
                hashes,
            }));
        });
    }
    out
}

/// The pre-judge's verdicts and the table's state are the same with the
/// prefetch on and off, over unchanged, changed, partial, `None` and
/// unknown-page runs, with the streak counted or not.
#[test]
fn h20_pf_prejudge_is_the_old_walk_exactly() {
    let forms = [(true, false), (false, true), (true, true)];
    for (streak, (pf, slab)) in [false, true]
        .into_iter()
        .flat_map(|s| forms.map(|f| (s, f)))
    {
        // The old walk: the hash map, no prefetch.
        let (a, pages) = table(4000, 300, 0x51, false);
        let (b, _) = table(4000, 300, 0x51, slab);
        a.force_hot_pf(false);
        b.force_hot_pf(pf);
        for t in [&a, &b] {
            t.force_hot_rearm(streak, 4, 512);
        }
        let mut runs = prehashed(&a, &pages, 9);
        // A run on a page the table does not hold, a partial one, a `None`.
        let mut odd = runs[3].unwrap();
        odd.run.page = PhysPage {
            section: SectionId(99),
            page: 1,
        };
        runs.insert(5, Some(odd));
        let mut part = runs[7].unwrap();
        part.partial = 1;
        runs.insert(8, Some(part));
        runs.insert(11, None);
        let (mut va, mut vb) = (Vec::new(), Vec::new());
        for _ in 0..3 {
            a.prejudge_hot_into(&runs, &mut va);
            b.prejudge_hot_into(&runs, &mut vb);
            assert_eq!(va, vb, "the verdicts");
        }
        assert!(va.contains(&Prejudged::Kept) && va.contains(&Prejudged::Changed));
        assert!(va.contains(&Prejudged::Other));
        assert_eq!(a.counters().same_value_drops, b.counters().same_value_drops);
        for &p in &pages {
            let (ia, ib) = (a.lock(), b.lock());
            let (ga, gb) = (ia.pages.get(&p).unwrap(), ib.pages.get(&p).unwrap());
            assert_eq!(
                (ga.hot, ga.armed, ga.hashed, ga.hashes, ga.streak),
                (gb.hot, gb.armed, gb.hashed, gb.hashes, gb.streak)
            );
        }
    }
}

/// Pushes a 64 MiB buffer through the caches (another core's work between
/// two releases).
fn evict(buf: &mut [u8]) {
    for i in (0..buf.len()).step_by(64) {
        buf[i] = buf[i].wrapping_add(1);
    }
    black_box(&buf);
}

fn median(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

/// `prejudge_hot_into` over ~700 hot pages (~2,300 units, the city-drive
/// carry) in a 400k-page table, by the hash map with its prefetch and by the
/// slab, with the caches cold (64 MiB pushed through between calls) and warm.
#[test]
#[ignore]
fn h20_bench_prejudge_hot_into() {
    let both = [false, true].map(|slab| table(400_000, 700, 0xabc, slab));
    let runs = prehashed(&both[0].0, &both[0].1, 30);
    let mut buf = vec![0u8; 64 << 20];
    let mut out = Vec::new();
    let mut line = |what: &str, evicts: bool, rounds: usize| {
        let mut ns = [Vec::new(), Vec::new()];
        let mut held = [Vec::new(), Vec::new()];
        for i in 0..rounds {
            let k = i % 2;
            if evicts {
                evict(&mut buf);
            }
            take_hot_judge_counts();
            let t0 = Instant::now();
            both[k].0.prejudge_hot_into(&runs, &mut out);
            ns[k].push(t0.elapsed().as_nanos() as u64);
            held[k].push(take_hot_judge_counts()[2]);
            black_box(&out);
        }
        let best = |v: &Vec<u64>| *v.iter().min().unwrap() as f64 / 1e3;
        let (least_hash, least_slab) = (best(&ns[0]), best(&ns[1]));
        let held = held.map(|v| median(v) as f64 / 1e3);
        let [hash, slab] = ns.map(|v| median(v) as f64);
        println!(
            "prejudge {what}: {} runs: hash {:.1} us ({:.0} ns/run), slab {:.1} us ({:.0} ns/run), {:.2}x; \
             least {least_hash:.1} and {least_slab:.1} us, lock held {:.1?} us",
            runs.len(),
            hash / 1e3,
            hash / runs.len() as f64,
            slab / 1e3,
            slab / runs.len() as f64,
            hash / slab,
            held
        );
    };
    line("cold", true, 120);
    line("warm", false, 2000);
}

/// What a page costs in one call over many (the calls the submit thread and
/// the title's faults make under the lock), one thread and six.
#[test]
#[ignore]
fn slab_bench_calls() {
    const TOTAL: u32 = 200_000;
    let mut r = Rng(0x77);
    let some: Vec<PhysPage> = (0..4096)
        .map(|_| {
            let i = (r.next() % u64::from(TOTAL)) as u32;
            PhysPage {
                section: SectionId(1 + i % 8),
                page: i / 8,
            }
        })
        .collect();
    let mut sorted = some.clone();
    sorted.sort_unstable();
    for slab in [false, true, false, true] {
        let (t, _) = table(TOTAL, 700, 0xabc, slab);
        let per = |threads: usize, f: &(dyn Fn(&GuardTable, &[PhysPage]) + Sync)| {
            // Each thread's best round (a loaded server spoils the others).
            let best = || {
                let round = || {
                    let t0 = Instant::now();
                    f(&t, &some);
                    t0.elapsed().as_nanos() as f64 / some.len() as f64
                };
                (0..100).map(|_| round()).fold(f64::MAX, f64::min)
            };
            std::thread::scope(|s| {
                let all: Vec<_> = (0..threads).map(|_| s.spawn(best)).collect();
                let sum: f64 = all.into_iter().map(|h| h.join().unwrap()).sum();
                sum / threads as f64
            })
        };
        let fault = |t: &GuardTable, pages: &[PhysPage]| {
            for p in pages {
                black_box(t.on_touch(*p, 0x3000, true));
            }
        };
        let look = |t: &GuardTable, _: &[PhysPage]| {
            black_box(t.tracked_units_many(&sorted));
        };
        println!(
            "{}: fault {:.0} ns (6 threads {:.0}), look {:.1} ns a page (6 threads {:.1})",
            if slab { "slab" } else { "hash" },
            per(1, &fault),
            per(6, &fault),
            per(1, &look),
            per(6, &look),
        );
    }
}

/// The longest hold while the table grows to 400k pages, 64 new ones a call.
#[test]
#[ignore]
fn slab_bench_growth() {
    for slab in [false, true, false, true] {
        let t = GuardTable::with_slab(slab);
        let mut us: Vec<u64> = (0..400_000u32 / 64)
            .map(|call| {
                let pages: Vec<PhysPage> = (0..64)
                    .map(|k| PhysPage {
                        section: SectionId(1 + call % 8),
                        page: call / 8 * 64 + k,
                    })
                    .collect();
                let t0 = Instant::now();
                black_box(t.after_push(&pages, &[]));
                t0.elapsed().as_micros() as u64
            })
            .collect();
        us.sort_unstable();
        println!(
            "{}: a call of 64 new pages: p50 {} us, p99 {} us, longest three {:?} us",
            if slab { "slab" } else { "hash" },
            us[us.len() / 2],
            us[us.len() * 99 / 100],
            &us[us.len() - 3..]
        );
    }
}

/// Pages forgotten and backed again (streaming) in a table that keeps its
/// size: the hash map cleans up after its removals now and then.
#[test]
#[ignore]
fn slab_bench_churn() {
    for slab in [false, true, false, true] {
        let (t, _) = table(50_000, 0, 0xabc, slab);
        let mut us: Vec<u64> = (0..6000u32)
            .map(|call| {
                let at = |n: u32| -> Vec<PhysPage> {
                    (0..64)
                        .map(|k| PhysPage {
                            section: SectionId(1 + n % 8),
                            page: n / 8 * 64 + k,
                        })
                        .collect()
                };
                let (gone, new) = (at(call), at(call + 50_000 / 64));
                let t0 = Instant::now();
                black_box(t.forget(&gone));
                black_box(t.after_push(&new, &[]));
                t0.elapsed().as_micros() as u64
            })
            .collect();
        us.sort_unstable();
        println!(
            "{}: 64 pages gone, 64 new: p50 {} us, p99 {} us, longest three {:?} us",
            if slab { "slab" } else { "hash" },
            us[us.len() / 2],
            us[us.len() * 99 / 100],
            &us[us.len() - 3..]
        );
    }
}
