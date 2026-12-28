//! What a bind costs by its runs and by its pages: run by name with `--ignored
//! --nocapture`. (Here through Linux's driver; on Windows the 10 s line's
//! `land_by_runs=` says it.)

use super::*;

#[test]
#[ignore]
fn vk_gpu_w15c_bind_time_by_runs_bench() {
    let Some(k) = Kit::for_test() else { return };
    let mut p = pool(k);
    let zero = Timeline::new(&k.dev).unwrap();
    let t = Timeline::new(&k.dev).unwrap();
    const N: usize = 2048;
    let pages: Vec<PhysPage> = (0..N as u32).map(|i| page(77, i)).collect();
    let mut got: Vec<Backing> = (p.back(&k.dev, &pages).unwrap().iter())
        .map(|b| b.1)
        .collect();
    got.sort_unstable_by_key(|b| (b.block, b.page));
    let mut value = 0;
    // (Pages, the most in a run.)
    for (n, row) in [(2048, 64), (2048, 4), (2048, 1), (256, 64), (256, 1)] {
        let mut ms = Vec::new();
        let mut runs = 0;
        for turn in 0..6u64 {
            let base = POOL_BASE + (90 << 30) + turn * (1 << 28);
            // Rows in an order that puts none behind the one it follows.
            let rows = n / row;
            let binds: Vec<Bind> = (0..n)
                .map(|i| {
                    let at = (i / row * 5 + 3) % rows * row + i % row;
                    Bind {
                        va: base + i as u64 * PAGE,
                        to: Some(got[at]),
                    }
                })
                .collect();
            p.bind(&binds);
            value += 1;
            let slot = slot(k, &t, value, (&zero, 0), (&zero, 0));
            let call = p.prepare_flush(&slot, Some([0, 0]));
            runs = call.runs();
            let at = Instant::now();
            call.call(&k.dev).unwrap();
            let called = at.elapsed();
            assert!(t.wait(&k.dev, value, 5 * SECOND).unwrap());
            if turn > 0 {
                ms.push([called, at.elapsed()].map(|d| d.as_secs_f64() * 1e3));
            }
            let off: Vec<Bind> = binds.iter().map(|b| Bind { va: b.va, to: None }).collect();
            p.bind(&off);
            value += 1;
            let slot = super::slot(k, &t, value, (&zero, 0), (&zero, 0));
            p.prepare_flush(&slot, Some([0, 0])).call(&k.dev).unwrap();
            assert!(t.wait(&k.dev, value, 5 * SECOND).unwrap());
        }
        ms.sort_by(|a, b| a[1].total_cmp(&b[1]));
        let m = ms[ms.len() / 2];
        eprintln!(
            "{n} pages, {runs} runs: call {:.2} ms, landed {:.2} ms",
            m[0], m[1]
        );
    }
    p.reclaim(&got);
}
