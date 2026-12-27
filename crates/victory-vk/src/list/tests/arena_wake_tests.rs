//! Arenas that go round between a coordinator and the reset thread
//! ([`arena_wake`]): none is lost, and what a return and a checkout cost.

use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};

use super::*;

fn pool(dev: &Device, trim: bool) -> CmdArenaPool {
    let mut p = CmdArenaPool::new(dev);
    Arc::get_mut(&mut p.resets.resets).unwrap().trim = arena_wake::Wake::new(trim);
    p
}

fn wait_for(what: &str, yes: impl Fn() -> bool) {
    let from = Instant::now();
    while !yes() {
        assert!(from.elapsed() < Duration::from_secs(10), "{what}");
        std::thread::yield_now();
    }
}

/// Threads that take and return arenas as fast as they can: each arena is
/// somewhere, none waits while too few are ready, and few are made.
#[test]
fn vk_gpu_no_arena_is_left_waiting_while_too_few_are_ready() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let p = pool(dev, true);
    std::thread::scope(|s| {
        for t in 0..4usize {
            let p = &p;
            s.spawn(move || {
                let mut held = Vec::new();
                for i in 0..4000usize {
                    if (i / (3 + t)) % 2 == 0 {
                        held.push(p.checkout(dev).unwrap());
                    } else if let Some(a) = held.pop() {
                        p.give_back(a);
                    }
                }
                held.into_iter().for_each(|a| p.give_back(a));
            });
        }
    });
    let rs = p.resets.resets.clone();
    wait_for("the thread resets what waits while few are ready", || {
        let (free, dirty) = (lock(&rs.free).len(), lock(&rs.dirty).len());
        rs.inflight.load(Relaxed) == 0
            && (dirty == 0 || (free >= arena_wake::LOW && dirty < arena_wake::BATCH))
    });
    // The ready ones go: the thread brings the rest before they run out.
    let (made, back) = p.counts();
    assert_eq!(made, back);
    let all: Vec<_> = (0..back).map(|_| p.checkout(dev).unwrap()).collect();
    assert_eq!(p.counts(), (made, 0), "no arena made while others waited");
    all.into_iter().for_each(|a| p.give_back(a));
    drop(rs);
    p.destroy(dev);
    k.vvl_check().unwrap();
}

/// Prints what a return and a checkout cost the thread that resets a list, a
/// return at a time; asserts nothing about time.
#[test]
fn vk_gpu_arena_return_bench() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    for lists in [4usize, 32] {
        let mut took = [const { [Vec::new(), Vec::new()] }; 2];
        let mut by = [[0u64; 2]; 2];
        let pools = [false, true].map(|trim| pool(dev, trim));
        for p in &pools {
            // As a run has: twice as many in reserve as lists.
            let all: Vec<_> = (0..lists * 3).map(|_| p.checkout(dev).unwrap()).collect();
            all.into_iter().for_each(|a| p.give_back(a));
        }
        let mut held = [0, 1].map(|i| {
            (0..lists)
                .map(|_| Some(pools[i].checkout(dev).unwrap()))
                .collect::<Vec<_>>()
        });
        for p in &pools {
            // (What it took to get here is not of the bench.)
            std::thread::sleep(Duration::from_millis(5));
            let rs = &p.resets.resets;
            rs.by_thread.store(0, Relaxed);
            rs.by_checkout.store(0, Relaxed);
        }
        for round in 0..6000 {
            let i = round / 50 % 2;
            let h = &mut held[i][round % lists];
            let a = h.take().unwrap();
            let t0 = Instant::now();
            pools[i].give_back(a);
            let t1 = Instant::now();
            *h = Some(pools[i].checkout(dev).unwrap());
            let t2 = Instant::now();
            took[i][0].push((t1 - t0).as_nanos() as f64);
            took[i][1].push((t2 - t1).as_nanos() as f64);
            // The list's barriers and its close.
            while t2.elapsed() < Duration::from_micros(10) {
                std::hint::spin_loop();
            }
        }
        for (i, p) in pools.into_iter().enumerate() {
            held[i].drain(..).flatten().for_each(|a| p.give_back(a));
            let rs = &p.resets.resets;
            by[i] = [rs.by_thread.load(Relaxed), rs.by_checkout.load(Relaxed)];
            p.destroy(dev);
        }
        for (i, t) in took.into_iter().enumerate() {
            let t = t.map(|mut t| {
                t.sort_unstable_by(f64::total_cmp);
                let mean = t.iter().sum::<f64>() / t.len() as f64;
                (t[t.len() / 2], mean)
            });
            eprintln!(
                "{lists:2} lists, wake {}: a return {:.0} ns (mean {:.0}), a checkout {:.0} ns \
                 (mean {:.0}); resets by the thread {}, by checkouts {}",
                ["at each return", "with cause"][i],
                t[0].0,
                t[0].1,
                t[1].0,
                t[1].1,
                by[i][0],
                by[i][1],
            );
        }
    }
    k.vvl_check().unwrap();
}
