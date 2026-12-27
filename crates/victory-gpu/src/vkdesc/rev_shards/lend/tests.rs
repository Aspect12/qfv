//! The loans, among threads that really have the priorities. (Under wine too:
//! its server keeps them, though Linux does not run threads by them.)

use std::sync::atomic::AtomicBool;
use std::sync::{Barrier, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};

use super::*;

/// The switch off (a test's A/B).
pub(super) static OFF: AtomicBool = AtomicBool::new(false);

/// The tests share the switch and measure time.
fn alone() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    let g = ONE.lock().unwrap_or_else(|e| e.into_inner());
    OFF.store(false, Relaxed);
    g
}

fn set_priority(p: i32) {
    // SAFETY: the pseudo handle of the calling thread.
    assert_ne!(unsafe { SetThreadPriority(GetCurrentThread(), p) }, 0);
    assert_eq!(os::priority(), p);
}

/// Waits until `what`, and says after 10 s that it never was.
fn until(what: &str, is: impl Fn() -> bool) {
    let t = Instant::now();
    while !is() {
        assert!(t.elapsed() < Duration::from_secs(10), "never: {what}");
        std::thread::sleep(Duration::from_micros(100));
    }
}

fn idle<T>(l: &Lock<T>) -> bool {
    l.urgent.load(Relaxed) == 0 && l.slots().all(|s| s.word.load(Relaxed) == 0)
}

fn nothing_held() -> bool {
    let o = OWN.get();
    o.holds == 0 && o.back == NO_LOAN
}

#[test]
fn serial_a_holder_is_raised_for_an_urgent_waiter_and_goes_back() {
    let _one = alone();
    for own in [2, 1, 0, -1] {
        for reads in [false, true] {
            let l = Lock::new(0u32);
            let held = Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(|| {
                    set_priority(own);
                    let (r, w) = if reads {
                        (Some(l.read().unwrap()), None)
                    } else {
                        (None, Some(l.write().unwrap()))
                    };
                    assert_eq!(os::priority(), own, "nobody waits");
                    held.wait();
                    until("raised", || os::priority() == TOP);
                    drop((r, w));
                    assert_eq!(os::priority(), own);
                    assert!(nothing_held());
                });
                s.spawn(|| {
                    set_priority(TOP);
                    held.wait();
                    *l.write().unwrap() += 1;
                    assert_eq!(os::priority(), TOP);
                });
            });
            assert!(idle(&l));
            assert_eq!(*l.read().unwrap(), 1);
        }
    }
}

#[test]
fn serial_every_reader_is_raised() {
    let _one = alone();
    let l = Lock::new(());
    let held = Barrier::new(READERS + 1);
    std::thread::scope(|s| {
        for _ in 0..READERS {
            s.spawn(|| {
                set_priority(2);
                let g = l.read().unwrap();
                held.wait();
                until("raised", || os::priority() == TOP);
                drop(g);
                assert_eq!(os::priority(), 2);
            });
        }
        s.spawn(|| {
            set_priority(TOP);
            held.wait();
            drop(l.write().unwrap());
        });
    });
    // One more reader than there are slots reads all the same.
    let all: Vec<_> = (0..=READERS).map(|_| l.read().unwrap()).collect();
    drop(all);
    assert!(idle(&l) && nothing_held());
}

#[test]
fn serial_a_raised_thread_stays_up_until_its_last_lock_goes() {
    let _one = alone();
    let (a, b) = (Lock::new(()), Lock::new(()));
    let held = Barrier::new(2);
    std::thread::scope(|s| {
        s.spawn(|| {
            set_priority(2);
            let (ga, gb) = (a.write().unwrap(), b.write().unwrap());
            held.wait();
            until("raised", || os::priority() == TOP);
            drop(ga);
            assert_eq!(os::priority(), TOP, "with the other lock held");
            drop(gb);
            assert_eq!(os::priority(), 2);
        });
        s.spawn(|| {
            set_priority(TOP);
            held.wait();
            drop(a.write().unwrap());
        });
    });
    assert!(idle(&a) && idle(&b));
}

#[test]
fn serial_who_takes_the_lock_past_an_urgent_waiter_raises_itself() {
    let _one = alone();
    std::thread::spawn(|| {
        let l = Lock::new(());
        set_priority(2);
        // As a waiter that sleeps.
        l.urgent.store(1, Relaxed);
        for _ in 0..3 {
            let g = l.write().unwrap();
            assert_eq!(os::priority(), TOP);
            drop(g);
            assert_eq!(os::priority(), 2);
            let g = l.read().unwrap();
            assert_eq!(os::priority(), TOP);
            // The title's own word is kept.
            set_priority(1);
            drop(g);
            assert_eq!(os::priority(), 1);
            set_priority(2);
        }
        assert!(nothing_held());
    })
    .join()
    .unwrap();
}

#[test]
fn serial_others_lend_nothing_and_neither_does_the_switch_off() {
    let _one = alone();
    for (waiter, off) in [(2, false), (TOP, true)] {
        OFF.store(off, Relaxed);
        let l = Lock::new(());
        let held = Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                set_priority(0);
                let g = l.write().unwrap();
                held.wait();
                std::thread::sleep(Duration::from_millis(30));
                assert_eq!(os::priority(), 0);
                drop(g);
                assert_eq!(os::priority(), 0);
            });
            s.spawn(|| {
                set_priority(waiter);
                held.wait();
                drop(l.write().unwrap());
            });
        });
        assert!(idle(&l));
    }
    OFF.store(false, Relaxed);
}

/// A stream of numbers below `n`.
fn numbers(seed: u64) -> impl FnMut(u64) -> u64 {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move |n| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) % n
    }
}

/// Threads of every priority take some of a few locks in ascending order, for
/// reading or for writing, and now and then sleep with them. Each thread is
/// soon over and another begins, so the system gives numbers out again. After
/// its last lock a thread always has its own priority, the locks shut out whom
/// they should, and nobody waits for ever.
#[test]
fn serial_no_loan_leaks_and_nobody_hangs_among_many_threads() {
    const LOCKS: usize = 4;
    let _one = alone();
    /// Two halves that differ only while a writer is at it.
    type Pair = [u64; 2];
    let locks: &'static [Lock<Pair>; LOCKS] =
        Box::leak(Box::new(std::array::from_fn(|_| Lock::new([0; 2]))));
    static WRITES: AtomicU64 = AtomicU64::new(0);
    static RAISED: AtomicU64 = AtomicU64::new(0);
    static ROUNDS: AtomicU64 = AtomicU64::new(0);
    let life = move |own: i32, seed: u64| {
        let mut n = numbers(seed);
        set_priority(own);
        for _ in 0..150 {
            let mask = 1 + n((1 << LOCKS) - 1);
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            for (i, l) in locks.iter().enumerate() {
                if mask >> i & 1 == 0 {
                } else if n(2) == 0 {
                    let g = l.read().unwrap();
                    assert_eq!(g[0], g[1]);
                    reads.push(g);
                } else {
                    let mut g = l.write().unwrap();
                    assert_eq!(g[0], g[1]);
                    g[0] += 1;
                    writes.push(g);
                    WRITES.fetch_add(1, Relaxed);
                }
            }
            if n(16) == 0 {
                std::thread::sleep(Duration::from_micros(200));
            }
            if own != TOP && os::priority() == TOP {
                RAISED.fetch_add(1, Relaxed);
            }
            for g in &mut writes {
                g[1] += 1;
            }
            // Not in the order of the taking, either.
            if n(2) == 0 {
                drop(reads);
                drop(writes);
            } else {
                drop(writes);
                drop(reads);
            }
            assert_eq!(os::priority(), own, "a loan leaked");
            assert!(nothing_held());
            ROUNDS.fetch_add(1, Relaxed);
        }
    };
    let end = Instant::now() + Duration::from_secs(4);
    let threads: Vec<_> = [TOP, TOP, 2, 2, 2, 2, 1, 0, -1]
        .into_iter()
        .enumerate()
        .map(|(i, own)| {
            std::thread::spawn(move || {
                let mut seed = i as u64 * 1_000_000 + 1;
                while Instant::now() < end {
                    seed += 1;
                    std::thread::spawn(move || life(own, seed)).join().unwrap();
                }
            })
        })
        .collect();
    let late = end + Duration::from_secs(30);
    while !threads.iter().all(|t| t.is_finished()) {
        assert!(Instant::now() < late, "a thread hangs");
        std::thread::sleep(Duration::from_millis(5));
    }
    threads.into_iter().for_each(|t| t.join().unwrap());
    assert!(locks.iter().all(idle));
    let sum: u64 = locks.iter().map(|l| l.read().unwrap()[1]).sum();
    assert_eq!(sum, WRITES.load(Relaxed));
    let raised = RAISED.load(Relaxed);
    eprintln!("{} rounds, raised in {raised}", ROUNDS.load(Relaxed));
    assert!(raised > 0, "no loan was ever made");
}

/// How long an urgent thread waits for a lock whose holder is off its
/// processor until somebody raises it (or `AWAY` is over: 3 to 12 ms in a
/// drive), with the switch off and on.
#[test]
fn serial_an_urgent_waiter_does_not_wait_for_a_starved_holder() {
    const AWAY: Duration = Duration::from_millis(8);
    const ROUNDS: usize = 40;
    let _one = alone();
    let run = |off: bool| {
        OFF.store(off, Relaxed);
        let l = Lock::new(());
        let (held, over) = (Barrier::new(2), Barrier::new(2));
        std::thread::scope(|s| {
            s.spawn(|| {
                set_priority(2);
                for _ in 0..ROUNDS {
                    let g = l.write().unwrap();
                    held.wait();
                    let t = Instant::now();
                    while t.elapsed() < AWAY && os::priority() < TOP {
                        std::thread::yield_now();
                    }
                    drop(g);
                    assert_eq!(os::priority(), 2);
                    over.wait();
                }
            });
            s.spawn(|| {
                set_priority(TOP);
                let mut took: Vec<_> = (0..ROUNDS)
                    .map(|_| {
                        held.wait();
                        let t = Instant::now();
                        drop(l.write().unwrap());
                        let took = t.elapsed();
                        over.wait();
                        took
                    })
                    .collect();
                took.sort_unstable();
                took
            })
            .join()
            .unwrap()
        })
    };
    let (off, on) = (run(true), run(false));
    OFF.store(false, Relaxed);
    let (mid, last) = (ROUNDS / 2, ROUNDS - 1);
    eprintln!(
        "behind a starved holder: off p50 {:?} max {:?}, on p50 {:?} max {:?}",
        off[mid], off[last], on[mid], on[last]
    );
    assert!(off[mid] > AWAY / 2, "{off:?}");
    assert!(on[mid] < AWAY / 4, "{on:?}");
}

/// Prints what a take and a release cost: a plain `RwLock`, the switch off and
/// on; free, and with six threads that all want the lock for a moment. Asserts
/// nothing about time.
#[test]
fn serial_bench_a_shards_lock() {
    const N: u32 = 20_000;
    let _one = alone();
    /// The time over the takes of all threads together.
    fn mean(threads: usize, once: &(dyn Fn() + Sync)) -> f64 {
        let ready = Barrier::new(threads);
        let one = || {
            set_priority(2);
            ready.wait();
            let t = Instant::now();
            for _ in 0..N {
                once();
            }
            t.elapsed().as_nanos() as f64
        };
        std::thread::scope(|s| {
            let all: Vec<_> = (0..threads).map(|_| s.spawn(one)).collect();
            let last = all.into_iter().map(|t| t.join().unwrap());
            last.fold(0.0, f64::max) / f64::from(N) / threads as f64
        })
    }
    let (plain, l) = (RwLock::new(0u64), Lock::new(0u64));
    for threads in [1, 6] {
        let mut ns = [f64::MAX; 6];
        for _ in 0..25 {
            let mut at = 0;
            let mut note = |once: &(dyn Fn() + Sync)| {
                ns[at] = ns[at].min(mean(threads, once));
                at += 1;
            };
            note(&|| *plain.write().unwrap() += 1);
            note(&|| {
                std::hint::black_box(*plain.read().unwrap());
            });
            for off in [true, false] {
                OFF.store(off, Relaxed);
                note(&|| *l.write().unwrap() += 1);
                note(&|| {
                    std::hint::black_box(*l.read().unwrap());
                });
            }
        }
        let [pw, pr, fw, fr, nw, nr] = ns;
        eprintln!(
            "{threads} threads, ns a take (of all together): write plain {pw:.1}, off {fw:.1}, on {nw:.1}; \
             read plain {pr:.1}, off {fr:.1}, on {nr:.1}"
        );
    }
    OFF.store(false, Relaxed);
}
