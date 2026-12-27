use super::*;

/// Noise in -1..1.
fn noise(seed: u32, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / 8_388_608.0 - 1.0
        })
        .collect()
}

/// A reverb of `n` samples: noise that dies away.
fn reverb(seed: u32, n: usize) -> Vec<f32> {
    let mut ir = noise(seed, n);
    for (i, v) in ir.iter_mut().enumerate() {
        *v *= 0.05 * (-4.0 * i as f32 / n as f32).exp();
    }
    ir
}

/// The largest difference from the old engine, of the old one's root mean
/// square, over `input` with `gains` by block.
fn worst(ir: &[f32], new: Ir, input: &[f32], gains: impl Fn(usize) -> [f32; 2]) -> f64 {
    let mut old = convolve::Convolver::new(ir).unwrap();
    let mut new = Convolver::with(Arc::new(new));
    let (mut power, mut n, mut most) = (0f64, 0usize, 0f64);
    for (t, block) in input.as_chunks::<B>().0.iter().enumerate() {
        let (mut a, mut b) = ([1f32; B], [2f32; B]);
        old.process(block, &mut a, gains(t));
        new.process(block, &mut b, gains(t));
        for (a, b) in a.iter().zip(&b) {
            power += f64::from(*a).powi(2);
            n += 1;
            most = most.max(f64::from(a - b).abs());
        }
    }
    most / (power / n as f64).sqrt()
}

/// Every length of partition, responses that end inside a window, at one's edge
/// and by a cut, and gains that stop and start: the old engine's sound.
#[test]
fn sounds_as_the_short_partitions_do() {
    for (seed, len) in [(1, 700), (2, 30 * B), (3, 41 * B + 17), (4, 100 * B - 1)] {
        let layout = convolve::layout(&reverb(seed, len));
        // As it is; without its trailer; cut off in the middle of its sound.
        let cut = layout.len() / N / 2 * N;
        for ir in [
            &layout[..],
            &layout[..layout.len() - N],
            &layout[..cut.max(N)],
        ] {
            for blocks in [0, 8, 16, 32] {
                let made = Ir::with(ir, |_| blocks).unwrap();
                let long = made.long_blocks;
                assert!(blocks == 0 || made.parts <= blocks + 1 || long == blocks);
                let input = noise(seed + 9, 150 * B);
                let gains = |t: usize| match t % 23 {
                    3..9 => [0.0, 0.0],
                    9 => [0.0, 1.0],
                    _ => [1.0, 0.8],
                };
                let off = worst(ir, made, &input, gains);
                assert!(
                    off < 1e-5,
                    "{len} samples, {} words, {blocks} blocks: {off}",
                    ir.len()
                );
            }
        }
    }
}

/// Bursts between silences longer and shorter than the response, and blocks with
/// words that are no numbers.
#[test]
fn silence_and_bad_words_are_as_before() {
    let ir = convolve::layout(&reverb(5, 40 * B));
    let mut input = noise(6, 300 * B);
    for (t, block) in input.as_chunks_mut::<B>().0.iter_mut().enumerate() {
        if !(t % 70 < 3 || (180..215).contains(&t)) {
            block.fill(0.0);
        }
        if t % 70 == 1 {
            block[5] = f32::NAN;
            block[6] = f32::INFINITY;
        }
    }
    let off = worst(&ir, Ir::with(&ir, |_| 8).unwrap(), &input, |_| [1.0, 1.0]);
    assert!(off < 1e-5, "{off}");
    // And exact silence where the old one gave it.
    let mut c = Convolver::with(Arc::new(Ir::with(&ir, |_| 8).unwrap()));
    let mut out = [1f32; B];
    for (t, block) in input.as_chunks::<B>().0.iter().enumerate() {
        c.process(block, &mut out, [1.0, 1.0]);
        if t % 70 > 48 && t < 180 {
            assert!(out.iter().all(|&v| v == 0.0), "block {t}");
        }
    }
}

/// Windows that are not of one list of samples stay in short partitions.
#[test]
fn windows_that_disagree_are_not_joined() {
    let mut ir = convolve::layout(&reverb(7, 60 * B));
    for v in &mut ir[40 * N..41 * N] {
        *v *= 1.01;
    }
    let made = Ir::with(&ir, |_| 8).unwrap();
    assert_eq!(made.long_blocks, 0);
    let off = worst(&ir, made, &noise(8, 90 * B), |_| [1.0, 1.0]);
    assert!(off < 1e-5, "{off}");
}

#[test]
fn streams_with_one_response_share_it() {
    let ir = convolve::layout(&reverb(11, 30 * B));
    let (a, b) = (Convolver::new(&ir).unwrap(), Convolver::new(&ir).unwrap());
    assert!(Arc::ptr_eq(&a.ir, &b.ir));
    assert!(Convolver::new(&ir[..100]).is_none());
    assert!(Convolver::new(&[]).is_none());
}

/// Microseconds a block, old and new, once the response's length of input has
/// come (`--ignored --nocapture`).
#[test]
#[ignore = "a measurement"]
fn speed() {
    let plan_us = |m: usize| {
        let (x, mut out) = (noise(3, 2 * m), vec![0f32; m]);
        let (mut re, mut im) = (vec![0f32; m], vec![0f32; m]);
        let mut best = [f64::MAX; 2];
        for _ in 0..200 {
            let at = std::time::Instant::now();
            Plan::of(m).forward(&x, &mut re, &mut im);
            let mid = std::time::Instant::now();
            Plan::of(m).inverse_upper(&mut re, &mut im, &mut out, 1.0 / m as f32);
            let took = [mid - at, mid.elapsed()].map(|d| d.as_secs_f64() * 1e6);
            best = [best[0].min(took[0]), best[1].min(took[1])];
        }
        best
    };
    for m in [1024, 8192, 16384, 32768] {
        println!("{m} points: {:.1?} us there and back", plan_us(m));
    }
    let input = noise(2, 64 * B);
    let run = |parts: usize, process: &mut dyn FnMut(&[f32], &mut [f32])| {
        let mut out = [0f32; B];
        let blocks = input.as_chunks::<B>().0;
        for block in blocks.iter().cycle().take(parts.next_multiple_of(64)) {
            process(block, &mut out);
        }
        let (mut best, mut most) = (f64::MAX, 0f64);
        for _ in 0..5 {
            let took = blocks.iter().map(|block| {
                let at = std::time::Instant::now();
                process(block, &mut out);
                at.elapsed().as_secs_f64() * 1e6
            });
            let (sum, max) = took.fold((0.0, 0f64), |(s, m), us| (s + us, m.max(us)));
            if sum / 64.0 < best {
                (best, most) = (sum / 64.0, max);
            }
        }
        (best, most)
    };
    for seconds in [0.25f32, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0, 30.0] {
        let ir = convolve::layout(&reverb(1, (seconds * 48_000.0) as usize));
        let parts = ir.len() / N;
        let mut old = convolve::Convolver::new(&ir).unwrap();
        let old = run(parts, &mut |i, o| old.process(i, o, [1.0, 0.9]));
        let mut line = format!("{seconds:5} s: old {:7.1} (most {:7.1})", old.0, old.1);
        for blocks in [0, 8, 16, 32] {
            let made = Ir::with(&ir, |_| blocks).unwrap();
            if made.long_blocks == blocks {
                let mut new = Convolver::with(Arc::new(made));
                let new = run(parts, &mut |i, o| new.process(i, o, [1.0, 0.9]));
                line += &format!(" | {blocks:2}: {:6.1} (most {:6.1})", new.0, new.1);
            }
        }
        println!("{line}");
    }
}
