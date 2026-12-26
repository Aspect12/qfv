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
/// over random frozen pages: the walk leaves the stamps that a range at a time
/// leaves.
#[test]
fn vk_cpu_p99_stamps_in_one_walk_are_those_of_a_range_at_a_time() {
    const PAGES: u64 = 700;
    for seed in 1..=8u64 {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (seed << 13));
        let mut pools = [cpu_pool(), cpu_pool()];
        for step in 1..400u64 {
            if rng.next(3) == 0 {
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
            let kind = [NameKind::Weak, NameKind::Broad, NameKind::Exact][rng.next(3) as usize];
            let (n, most) = (rng.next(30), [2, 200][rng.next(2) as usize]);
            let named = spans(&mut rng, n, most, PAGES);
            let (q, v) = (rng.next(3) as usize, step - rng.next(step.min(4)));
            for (many, p) in pools.iter_mut().enumerate() {
                p.stamp_spans_as(many == 1, kind, q, v, &named);
            }
        }
        let [a, b] = &pools;
        assert!(a.hold.frozen.len() > 50 && a.hold.frozen == b.hold.frozen);
        for page in 0..PAGES as usize + 210 {
            assert_eq!(a.stamps.get(page), b.stamps.get(page), "page {page}");
            assert_eq!(a.exact.get(page), b.exact.get(page), "page {page}");
            let broad = |p: &SparsePool| p.hold.broad.get(page);
            assert_eq!(broad(a), broad(b), "page {page}");
        }
        // No handles to destroy: nothing was made.
        pools.into_iter().for_each(std::mem::forget);
    }
}

/// A batch's stamps: 2,500 small ranges over 4 GiB and 40 wide ones, 300 frozen
/// pages, other work on the caches between two batches. Release build,
/// `vk_cpu_p99_bench_stamp_walk --ignored --nocapture`.
#[test]
#[ignore]
fn vk_cpu_p99_bench_stamp_walk() {
    let mut other = vec![1u8; 48 << 20];
    for frozen in [0u64, 300, 3000] {
        for many in [false, true] {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
            let mut p = cpu_pool();
            for _ in 0..frozen {
                p.hold
                    .frozen
                    .insert(rng.next(65_536) * PAGE, Readers::default());
            }
            let mut us: Vec<f64> = Vec::new();
            for v in 1..=300u64 {
                let exact = spans(&mut rng, 2500, 3, 65_536);
                let weak = spans(&mut rng, 40, 4000, 65_536);
                other.iter_mut().step_by(64).for_each(|b| *b ^= 1);
                let t = std::time::Instant::now();
                p.stamp_spans_as(many, NameKind::Weak, 0, v, &weak);
                p.stamp_spans_as(many, NameKind::Exact, 0, v, &exact);
                us.push(t.elapsed().as_secs_f64() * 1e6);
            }
            us.sort_by(f64::total_cmp);
            println!(
                "bench stamps, {frozen} frozen, one walk {many}: {:.0} us, p95 {:.0}, p99 {:.0}",
                us[150], us[285], us[297]
            );
            std::mem::forget(p);
        }
    }
}
