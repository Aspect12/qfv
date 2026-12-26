use std::sync::Mutex;
use std::time::{Duration, Instant};

use victory_mem::{PAGE, Producer, Range};

use super::super::tests::{RING, Rig, pattern, recorded};
use super::super::{ALIGN, StagingRing, par_run, par_shares, push_threads};
use super::MIN;
use crate::mem::claim_pool;
use crate::mem::staging::Direction;
use crate::testkit::Kit;

/// Releases that back `n` new pages and push runs of the pages before them:
/// the pool holds the title's bytes everywhere, with fills on either side of
/// [`MIN`], with a guard on every page and without.
#[test]
fn vk_gpu_p99_fills_beside_pushed_runs_hold_the_titles_bytes() {
    let Some(k) = Kit::for_test() else { return };
    for (slot, guards) in [(70, false), (71, true)] {
        let rig = Rig::new(k, slot, RING, guards);
        let mut want: Vec<Vec<u8>> = Vec::new();
        for n in [MIN - 1, MIN, 40, 3, 25] {
            let old = want.len();
            for i in 0..old {
                // A run of some units, another in each page.
                let (at, len) = ((i % 13) * 4096 + 64, 4096 * (1 + i % 3));
                let new = pattern((old + i) as u8, len);
                rig.bytes.patch(rig.phys(i as u32), at, &new);
                let run = Range::new(rig.va(i as u64) + at as u64, len as u64);
                rig.engine.record(run, Producer::Hle);
                want[i][at..at + len].copy_from_slice(&new);
            }
            for i in old..old + n {
                rig.page_at(i as u64, i as u32, i as u8);
                want.push(pattern(i as u8, PAGE as usize));
            }
            let all = Range::new(rig.va(0), want.len() as u64 * PAGE);
            rig.release(&[&recorded(&[all], &[])]);
            for (i, w) in want.iter().enumerate() {
                let got = rig.pool_read(rig.va(i as u64), PAGE);
                assert!(got == *w, "{n} new pages: page {i}");
            }
        }
        rig.finish();
    }
    k.vvl_check().unwrap();
}

/// Copies with stores that go past the caches (AVX2).
///
/// # Safety
/// As `std::ptr::copy_nonoverlapping`; `dst` 32-aligned, `len` a multiple of
/// 128.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::{_mm_sfence, _mm256_loadu_si256, _mm256_stream_si256};
    for at in (0..len).step_by(128) {
        // SAFETY: inside both (the caller's).
        unsafe {
            let (s, d) = (src.add(at), dst.add(at));
            let four: [_; 4] = std::array::from_fn(|i| _mm256_loadu_si256(s.add(32 * i).cast()));
            for (i, x) in four.into_iter().enumerate() {
                _mm256_stream_si256(d.add(32 * i).cast(), x);
            }
        }
    }
    _mm_sfence();
}

fn percentiles(name: &str, mut us: Vec<f64>) {
    us.sort_by(f64::total_cmp);
    let at = |p: usize| us[us.len() * p / 100];
    println!(
        "bench {name}: {:.0} us, p95 {:.0}, p99 {:.0}",
        at(50),
        at(95),
        at(99)
    );
}

/// `n` new pages copied from memory the caches do not hold into the up ring: by
/// one thread and on the release's pool, with plain stores and with stores past
/// the caches. The ring goes round, as in the title: the caches do not hold the
/// destination either. Release build, `vk_gpu_p99_bench_fill_copy --ignored --nocapture`.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore]
fn vk_gpu_p99_bench_fill_copy() {
    let Some(k) = Kit::for_test() else { return };
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let ring = StagingRing::new(&k.dev, 64 << 20, 4).unwrap();
    let page = PAGE as usize;
    let src: Vec<u8> = (0..256usize << 20).map(|i| ((i * 31) >> 7) as u8).collect();
    let total = src.len() / page;
    let mut at = 0;
    let mut held = Vec::new();
    let mut take = |len: usize| {
        loop {
            match ring.take(Direction::Up, len as u64, ALIGN.max(32)) {
                Ok(s) => {
                    held.push(s.ticket);
                    return s;
                }
                Err(_) => ring.cancel(&std::mem::take(&mut held)),
            }
        }
    };
    // Every page of it there.
    for _ in 0..(256 << 20) / page {
        // SAFETY: a page of ours.
        unsafe { take(page).ptr.write_bytes(1, page) };
    }
    for n in [1usize, 2, 4, 7, 16, 64, 256] {
        for (pool, past) in [(false, false), (false, true), (true, false), (true, true)] {
            let us = (0..200)
                .map(|_| {
                    at = (at + n * 7 + 1) % (total - n);
                    let to = take(n * page);
                    let (from, dst) = (src[at * page..].as_ptr() as usize, to.ptr as usize);
                    let copy = |i: usize| {
                        let (s, d) = ((from + i * page) as *const u8, (dst + i * page) as *mut u8);
                        // SAFETY: page `i` of `n` in both; AVX2 is there.
                        unsafe {
                            if past {
                                stream(s, d, page);
                            } else {
                                std::ptr::copy_nonoverlapping(s, d, page);
                            }
                        }
                    };
                    // The pool's threads sleep between two releases.
                    std::thread::sleep(Duration::from_micros(200));
                    let t = Instant::now();
                    if pool {
                        par_run(true, push_threads().min(n), n, |share, shares| {
                            (n * share / shares..n * (share + 1) / shares).for_each(copy);
                        });
                    } else {
                        (0..n).for_each(copy);
                    }
                    t.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            percentiles(
                &format!("{n} pages, pool {pool}, past the caches {past}"),
                us,
            );
        }
    }
    ring.destroy(&k.dev);
}

/// The submitting thread's time for `n` new pages, each guarded for 8 us (one
/// at a time, as the calls for one process) and copied, and for 300 us of its
/// own work (the pushed runs): after each other and beside. Release build,
/// `vk_cpu_p99_bench_fill_beside --ignored --nocapture`.
#[test]
#[ignore]
fn vk_cpu_p99_bench_fill_beside() {
    let page = PAGE as usize;
    let src: Vec<u8> = (0..64usize << 20).map(|i| ((i * 31) >> 7) as u8).collect();
    let mut dst = vec![0u8; 512 * page];
    let spin = |us: u64| {
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(us) {
            std::hint::spin_loop();
        }
    };
    for n in [MIN, 16, 64, 230, 500] {
        for beside in [false, true] {
            let to = dst.as_mut_ptr() as usize;
            let guard = Mutex::new(());
            let us = (0..150)
                .map(|k| {
                    let from = src[(k * 13 % 500) * page..].as_ptr() as usize;
                    let fill = |share: usize, shares: usize| {
                        for i in n * share / shares..n * (share + 1) / shares {
                            {
                                let _g = guard.lock().unwrap();
                                spin(8);
                            }
                            let (s, d) =
                                ((from + i * page) as *const u8, (to + i * page) as *mut u8);
                            // SAFETY: page `i` of `n` in both.
                            unsafe { std::ptr::copy_nonoverlapping(s, d, page) };
                        }
                    };
                    std::thread::sleep(Duration::from_micros(200));
                    let threads = push_threads().min(n);
                    let t = Instant::now();
                    if beside {
                        claim_pool::beside(par_shares(threads, n), fill, || spin(300));
                    } else {
                        par_run(true, threads, n, fill);
                        spin(300);
                    }
                    t.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            percentiles(
                &format!("{n} new pages and 300 us of runs, beside {beside}"),
                us,
            );
        }
    }
}
