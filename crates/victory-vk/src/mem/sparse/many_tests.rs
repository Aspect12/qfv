use std::collections::BTreeMap;

use super::super::hold::Readers;
use super::super::tests::cpu_pool;
use super::*;

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// `n` ranges of up to `most` pages in the first `within` pages, in order and
/// apart.
fn spans(rng: &mut Rng, n: u64, most: u64, within: u64) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = (0..n)
        .map(|_| {
            let s = rng.next(within);
            (s * PAGE, (s + 1 + rng.next(most)) * PAGE)
        })
        .collect();
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (s, e) in v {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// Random names of every kind on both queues, values that go back among them,
/// over random frozen pages: a batch's names in one go leave the stamps that a
/// range at a time leaves. Those of a broad name's page that an exact one names
/// too are the exact one's alone, which says as much of a page that is gone.
#[test]
fn vk_cpu_p99_stamps_in_one_walk_are_those_of_a_range_at_a_time() {
    const PAGES: u64 = 700;
    for seed in 1..=8u64 {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (seed << 13));
        let mut pools = [cpu_pool(), cpu_pool(), cpu_pool()];
        for step in 1..200u64 {
            if rng.next(2) == 0 {
                let off = rng.next(PAGES) * PAGE;
                let r = Readers {
                    all: [rng.next(step), 0],
                    gone: rng.next(2) == 0,
                    ..Readers::default()
                };
                for p in &mut pools {
                    p.hold.frozen.insert(off, r);
                }
            }
            let mut some = || {
                let (n, most) = (rng.next(30), [2, 200][rng.next(2) as usize]);
                spans(&mut rng, n, most, PAGES)
            };
            let mut names = Names {
                own: some(),
                weak: some(),
                broad: some(),
                exact: some(),
                ..Names::default()
            };
            names.broad.extend(names.exact.iter());
            let all_broad = names.broad.clone();
            names.finish();
            let (q, v) = (rng.next(3) as usize, step - rng.next(step.min(4)));
            pools[0].stamp_names_as(true, q, v, &names);
            pools[1].stamp_names_as(false, q, v, &names);
            // Every name as it came.
            pools[2].stamp_names_as(false, q, v, &names);
            all_broad
                .iter()
                .for_each(|&(s, e)| pools[2].stamp_broad(q, v, s, e - s));
        }
        let [a, b, c] = &pools;
        assert!(a.hold.frozen.len() > 50 && a.hold.frozen == b.hold.frozen);
        let max = |a: [u64; 2], b: [u64; 2]| [a[0].max(b[0]), a[1].max(b[1])];
        for page in 0..PAGES as usize + 210 {
            for p in [b, c] {
                assert_eq!(a.stamps.get(page), p.stamps.get(page), "page {page}");
                assert_eq!(a.exact.get(page), p.exact.get(page), "page {page}");
                let known = |p: &SparsePool| {
                    let off = page as u64 * PAGE;
                    let r = p.readers_at(off);
                    (r.all, r.exact, r.gone, max(r.broad, r.exact))
                };
                assert_eq!(known(a), known(p), "page {page}");
            }
            let broad = |p: &SparsePool| p.hold.broad.get(page);
            assert_eq!(broad(a), broad(b), "page {page}");
        }
        // No handles to destroy: nothing was made.
        pools.into_iter().for_each(std::mem::forget);
    }
}

/// A batch's stamps as they were made before: a look into an ordered map of the
/// frozen pages for each range (`walk` off), or wave 7A's walk through it and
/// its passes, one a kind.
struct Before {
    frozen: BTreeMap<u64, Readers>,
    /// Of all, broad and exact names.
    stamps: [Stamps; 3],
}

impl Before {
    fn stamp(&mut self, walk: bool, v: u64, kinds: [&Spans; 3]) {
        for (kind, spans) in kinds.into_iter().enumerate() {
            let note = |r: &mut Readers| match kind {
                1 => {
                    r.broad[0] = r.broad[0].max(v);
                    r.all[0] = if r.gone { r.all[0] } else { r.all[0].max(v) };
                }
                _ => {
                    r.all[0] = r.all[0].max(v);
                    r.exact[0] = r.exact[0].max(v);
                }
            };
            let page = |off: u64| (off / PAGE) as usize;
            if !walk {
                for &(s, e) in spans {
                    if kind > 0 {
                        self.frozen.range_mut(s..e).for_each(|(_, r)| note(r));
                        self.stamps[kind].stamp(page(s), page(e), 0, v);
                    }
                    self.stamps[0].stamp(page(s), page(e), 0, v);
                }
                continue;
            }
            if let (1.., Some(a), Some(b)) = (kind, spans.first(), spans.last()) {
                let mut left = spans.iter().peekable();
                for (&off, r) in self.frozen.range_mut(a.0..b.1) {
                    while left.next_if(|s| s.1 <= off).is_some() {}
                    match left.peek() {
                        Some(s) if s.0 <= off => note(r),
                        Some(_) => {}
                        None => break,
                    }
                }
                self.stamps[kind].stamp_spans(spans, 0, v);
            }
            self.stamps[0].stamp_spans(spans, 0, v);
        }
    }
}

/// A batch's stamps under the pool's lock: 20 to 2,500 small ranges over 4 GiB,
/// 20 wide broad ones and 40 weak ones, with frozen pages all over; other work on
/// the caches between two batches. Release build,
/// `vk_cpu_p99_bench_stamp_walk --ignored --nocapture`.
#[test]
#[ignore]
fn vk_cpu_p99_bench_stamp_walk() {
    const WITHIN: u64 = 65_536;
    let mut other = vec![1u8; 48 << 20];
    for (n, frozen) in [
        (20, 3000u64),
        (100, 3000),
        (500, 300),
        (500, 3000),
        (2500, 3000),
    ] {
        // The ways take turns, batch by batch, each with stamps of its own.
        let ways = ["a range at a time", "wave 7a", "=0", "now"];
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut pools = ways.map(|_| cpu_pool());
        let mut before = ways.map(|_| Before {
            frozen: BTreeMap::new(),
            stamps: [Stamps::new(), Stamps::new(), Stamps::new()],
        });
        for _ in 0..frozen {
            let off = rng.next(WITHIN) * PAGE;
            for p in &mut pools {
                p.hold.frozen.insert(off, Readers::default());
            }
            for b in &mut before {
                b.frozen.insert(off, Readers::default());
            }
        }
        let mut us = ways.map(|_| Vec::new());
        let mut made: Vec<f64> = Vec::new();
        for v in 1..=200u64 {
            let exact = spans(&mut rng, n, 3, WITHIN);
            let weak = spans(&mut rng, 40, 4000, WITHIN);
            let mut broad = spans(&mut rng, 20, 600, WITHIN);
            broad.extend(&exact);
            join(&mut broad);
            let mut names = Names {
                weak,
                broad,
                exact,
                ..Names::default()
            };
            let was = [&names.weak, &names.broad, &names.exact].map(Clone::clone);
            let t = std::time::Instant::now();
            names.finish();
            made.push(t.elapsed().as_secs_f64() * 1e6);
            for k in 0..ways.len() {
                let k = (k + v as usize) % ways.len();
                other.iter_mut().step_by(64).for_each(|b| *b ^= 1);
                let t = std::time::Instant::now();
                match k {
                    3 => pools[k].stamp_names_as(true, 0, v, &names),
                    2 => pools[k].stamp_names_as(false, 0, v, &names),
                    _ => before[k].stamp(k == 1, v, was.each_ref()),
                }
                us[k].push(t.elapsed().as_secs_f64() * 1e6);
            }
        }
        made.sort_by(f64::total_cmp);
        println!(
            "bench stamps, {n} ranges, {frozen} frozen: names made in {:.0} us without the lock",
            made[made.len() / 2]
        );
        for (way, mut us) in ways.into_iter().zip(us) {
            us.sort_by(f64::total_cmp);
            let mean = us.iter().sum::<f64>() / us.len() as f64;
            println!(
                "bench stamps, {n} ranges, {frozen} frozen, {way}: mean {mean:.0} us, p50 {:.0}, p95 {:.0}",
                us[us.len() / 2],
                us[us.len() * 95 / 100],
            );
        }
        pools.into_iter().for_each(std::mem::forget);
    }
    std::hint::black_box(&other);
}
