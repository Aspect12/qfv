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

/// How long a burst's bind takes in a worn pool, its pages placed over the
/// longest stretches and by rows: 2,600 pages in rows of one to four, over free
/// stretches of like lengths.
#[test]
#[ignore]
fn vk_gpu_w17b_burst_in_a_worn_pool_bench() {
    let Some(k) = Kit::for_test() else { return };
    let mut p = pool(k);
    let zero = Timeline::new(&k.dev).unwrap();
    let t = Timeline::new(&k.dev).unwrap();
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut below = |n: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % n
    };
    // 8,192 pages, of which about 4,000 are free again.
    let all: Vec<PhysPage> = (0..8192).map(|i| page(78, i)).collect();
    let mut used: Vec<Backing> = (p.back(&k.dev, &all).unwrap().iter())
        .map(|b| b.1)
        .collect();
    used.sort_unstable_by_key(|b| (b.block, b.page));
    let (mut free, mut kept, mut at) = (Vec::new(), Vec::new(), 0);
    while at < used.len() {
        for to in [&mut free, &mut kept] {
            let n = (1 + below(4) as usize).min(used.len() - at);
            to.extend_from_slice(&used[at..at + n]);
            at += n;
        }
    }
    p.reclaim(&free);
    let mut lens: Vec<u32> = Vec::new();
    while lens.iter().sum::<u32>() < 2600 {
        lens.push(1 + below(4) as u32);
    }
    let n = lens.iter().sum::<u32>() as usize;
    let pages: Vec<PhysPage> = (0..n as u32).map(|i| page(79, i)).collect();
    let mut value = 0;
    // One of each in turn, at the same addresses: the card's clocks wander.
    let mut ms = [Vec::new(), Vec::new()];
    let mut runs = [0; 2];
    let mut rows = 0;
    let blocks = p.bytes().0;
    for turn in 0..32u64 {
        let by_rows = (turn + turn / 2) % 2 == 1;
        let lens_by = by_rows.then_some(&lens[..]);
        let got = p.back_rows(&k.dev, &pages, lens_by).unwrap();
        // A page between the rows, so that none joins the next.
        let mut va = POOL_BASE + (92 << 30) + turn / 2 % 4 * (1 << 29);
        let mut binds = Vec::new();
        let mut left = got.iter();
        for &len in &lens {
            for b in left.by_ref().take(len as usize) {
                binds.push(Bind { va, to: Some(b.1) });
                va += PAGE;
            }
            va += PAGE;
        }
        p.bind(&binds);
        value += 1;
        let at_value = slot(k, &t, value, (&zero, 0), (&zero, 0));
        let call = p.prepare_flush(&at_value, Some([0; 2]));
        runs[usize::from(by_rows)] = call.runs();
        rows = call.rows();
        let at = Instant::now();
        call.call(&k.dev).unwrap();
        assert!(t.wait(&k.dev, value, 5 * SECOND).unwrap());
        // (The first of each address touch it.)
        if turn >= 8 {
            ms[usize::from(by_rows)].push(at.elapsed().as_secs_f64() * 1e3);
        }
        let off: Vec<Bind> = binds.iter().map(|b| Bind { va: b.va, to: None }).collect();
        p.bind(&off);
        value += 1;
        let off_value = slot(k, &t, value, (&zero, 0), (&zero, 0));
        let call = p.prepare_flush(&off_value, Some([0; 2]));
        call.call(&k.dev).unwrap();
        assert!(t.wait(&k.dev, value, 5 * SECOND).unwrap());
        let back: Vec<Backing> = got.iter().map(|b| b.1).collect();
        p.reclaim(&back);
    }
    assert_eq!(p.bytes().0, blocks, "no block more");
    for ((what, mut ms), runs) in ["longest", "rows"].into_iter().zip(ms).zip(runs) {
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "{what}: {n} pages in {rows} rows, {runs} runs: landed {:.2} ms ({:.2} to {:.2}, {})",
            ms[ms.len() / 2],
            ms[0],
            ms[ms.len() - 1],
            ms.len()
        );
    }
    p.reclaim(&kept);
}
