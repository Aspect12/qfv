//! [`ArmWork`]'s tests, and what sharing an arm saves a release that backs new
//! pages (`vk_cpu_p99_bench_arm_help --ignored --nocapture`, release build).

use std::time::{Duration, Instant};

use super::*;
use victory_mem::engine::p99;
use victory_mem::guard::{GuardOp, Protect};
use victory_mem::{Backing, PAGE, Range, SectionId};

const BASE: u64 = 0x8_0000_0000;

fn page(n: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1),
        page: n,
    }
}

/// An engine whose protector is `p`, and the arm of its `n` new pages.
fn fresh(n: u32, p: Box<dyn victory_mem::engine::Protector>) -> (Arc<Engine>, ArmOps) {
    fresh_apart(n, 1, p)
}

/// [`fresh`] with only every `apart`th page of the section.
fn fresh_apart(
    n: u32,
    apart: u32,
    p: Box<dyn victory_mem::engine::Protector>,
) -> (Arc<Engine>, ArmOps) {
    let all = Range::new(BASE, u64::from(n) * PAGE);
    let e = Arc::new(Engine::new(all));
    e.set_protector(p);
    for k in 0..n {
        e.map(BASE + u64::from(k) * PAGE, page(k * apart));
    }
    let plan = e.begin_submission(1, &[all]);
    let backed: Vec<_> = plan
        .back
        .iter()
        .map(|&p| {
            let page = p.page;
            (p, Backing { block: 1, page })
        })
        .collect();
    e.backed_many(&backed);
    let ops = e.arm_split_fresh(&plan, true).expect("newly backed");
    (e, ops)
}

/// Records every op.
struct Rec(Arc<Mutex<Vec<GuardOp>>>);

impl victory_mem::engine::Protector for Rec {
    fn protect(&self, ops: &[GuardOp]) {
        std::thread::yield_now();
        self.0.lock().unwrap().extend_from_slice(ops);
    }
}

/// With no helper at all, a wait for one page guards that page's part and no
/// other, and the rest is done by the wait for all.
#[test]
fn vk_cpu_p99_a_wait_does_the_part_it_needs() {
    const N: u32 = 150;
    // A run of pages is guarded at once, up to a limit; pages apart a few at a
    // time, and a run too with the switch off.
    for (joined, apart, few) in [
        (true, 1, p99::ARM_RUN_MAX),
        (true, 2, p99::ARM_CHUNK_SHARED),
        (false, 1, p99::ARM_CHUNK_SHARED),
    ] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (e, ops) = fresh_apart(N, apart, Box::new(Rec(seen.clone())));
        let w = ArmWork::new(e.clone(), ops.joined(joined), true);
        let of = page(20 * apart);
        let at = w.fresh().iter().position(|&p| p == of).unwrap();
        w.need(w.part_of(at));
        assert_eq!(seen.lock().unwrap().len(), few);
        assert!(seen.lock().unwrap().iter().any(|o| o.page == of));
        assert_eq!(e.guards.tracked(of), Some(Protect::WriteGuard));
        let armed = (0..N)
            .filter(|&k| e.guards.tracked(page(k * apart)).is_some())
            .count();
        assert_eq!(armed, few, "no other part");
        w.all_parts().for_each(|i| w.need(i));
        assert_eq!(seen.lock().unwrap().len() as u32, N);
    }
}

/// A protector that says it made one OS call a page (each page a view of its
/// own): the next arm's parts are short again, so that no wait is for 64 calls.
#[test]
fn vk_cpu_p99_pages_that_are_views_each_are_guarded_a_few_at_a_time() {
    struct Views(AtomicBool);
    impl victory_mem::engine::Protector for Views {
        fn protect(&self, ops: &[GuardOp]) {
            let one = self.0.load(Ordering::Relaxed) && !ops.is_empty();
            victory_mem::engine::note_os_protects(if one { 1 } else { ops.len() as u64 });
        }
    }
    for (one, most) in [(false, p99::ARM_CHUNK_SHARED), (true, p99::ARM_RUN_MAX)] {
        let (e, ops) = fresh(200, Box::new(Views(AtomicBool::new(one))));
        let ops = ops.joined(true);
        assert_eq!(e.arm_parts(&ops, true)[1][0], p99::ARM_RUN_MAX);
        e.arm_protect(&ops);
        assert_eq!(e.arm_parts(&ops, true)[1][0], most, "one call a run: {one}");
    }
}

/// New pages in one view, or a view each, guarded by `vk-arm` and the threads
/// that copy them. The protector is xmem's but for the OS: one `mprotect` for
/// pages that follow one another in a view, with six threads of the process
/// running (which it interrupts, and which make it wait).
/// `vk_cpu_p99_bench_arm_coalesce --ignored --nocapture`, release build.
#[cfg(target_os = "linux")]
#[test]
#[ignore]
fn vk_cpu_p99_bench_arm_coalesce() {
    use std::ffi::{c_int, c_void};
    use std::sync::atomic::AtomicU64;
    unsafe extern "C" {
        fn mmap(
            at: *mut c_void,
            n: usize,
            prot: c_int,
            how: c_int,
            fd: c_int,
            o: i64,
        ) -> *mut c_void;
        fn mprotect(at: *mut c_void, n: usize, prot: c_int) -> c_int;
        fn munmap(at: *mut c_void, n: usize) -> c_int;
    }
    struct Os {
        at: usize,
        /// A view a page.
        each: bool,
        calls: Arc<AtomicU64>,
        ns: Arc<AtomicU64>,
    }
    impl victory_mem::engine::Protector for Os {
        fn protect(&self, ops: &[GuardOp]) {
            let t = Instant::now();
            let mut calls = 0;
            for run in ops.chunk_by(|a, b| !self.each && a.page.page + 1 == b.page.page) {
                let at = self.at + run[0].page.page as usize * PAGE as usize;
                // SAFETY: inside the mapping, which outlives the arm. Read-only.
                let r = unsafe { mprotect(at as *mut c_void, run.len() * PAGE as usize, 1) };
                assert_eq!(r, 0);
                calls += 1;
            }
            victory_mem::engine::note_os_protects(calls);
            self.calls.fetch_add(calls, Ordering::Relaxed);
            self.ns
                .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    std::hint::spin_loop();
                }
            });
        }
        for n in [128u32, 512] {
            for each in [false, true] {
                for joined in [false, true] {
                    let (calls, ns) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
                    let (mut us, mut all) = (Vec::new(), [0; 2]);
                    const ROUNDS: u64 = 60;
                    for _ in 0..ROUNDS {
                        let len = n as usize * PAGE as usize;
                        // SAFETY: private, anonymous, read and write.
                        let at = unsafe { mmap(std::ptr::null_mut(), len, 3, 0x22, -1, 0) };
                        assert_ne!(at as isize, -1);
                        // SAFETY: just mapped, `len` bytes.
                        unsafe { std::ptr::write_bytes(at.cast::<u8>(), 1, len) };
                        let os = Os {
                            at: at as usize,
                            each,
                            calls: calls.clone(),
                            ns: ns.clone(),
                        };
                        let (e, ops) = fresh(n, Box::new(os));
                        if each {
                            // As the arms before it told.
                            e.arm_protect(&ops);
                            // SAFETY: as above.
                            unsafe { mprotect(at, len, 3) };
                        }
                        // (Of this arm only.)
                        for c in [&calls, &ns] {
                            c.store(0, Ordering::Relaxed);
                        }
                        let work = Arc::new(ArmWork::new(e, ops.joined(joined), true));
                        let t = Instant::now();
                        let ticket = super::super::arm_async::post_for_bench(&work);
                        super::super::claim_pool::run(24, |s, of| {
                            let step = (n as usize).div_ceil(of);
                            for k in (s * step)..((s + 1) * step).min(n as usize) {
                                ticket.wait_fresh(work.fresh()[k]);
                            }
                        });
                        drop(ticket);
                        us.push(t.elapsed().as_secs_f64() * 1e6);
                        for (sum, c) in all.iter_mut().zip([&calls, &ns]) {
                            *sum += c.load(Ordering::Relaxed);
                        }
                        drop(work);
                        // SAFETY: mapped above; no arm is left that uses it.
                        unsafe { munmap(at, len) };
                    }
                    us.sort_by(f64::total_cmp);
                    println!(
                        "bench arm: {n} pages, a view each {each}, coalesce {joined}: {} OS calls, \
                         until all are guarded p50 {:.0} us, p95 {:.0}, in the protector {:.0} us",
                        all[0] / ROUNDS,
                        us[us.len() / 2],
                        us[us.len() * 95 / 100],
                        all[1] as f64 / ROUNDS as f64 / 1e3
                    );
                }
            }
        }
        stop.store(true, Ordering::Relaxed);
    });
}

/// Many threads that take and need the parts at once: each page is protected
/// once, and before the wait for it returns.
#[test]
fn vk_cpu_p99_parts_shared_by_threads_are_each_done_once() {
    const N: u32 = 203;
    for round in 0..30 {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (e, ops) = fresh(N, Box::new(Rec(seen.clone())));
        let w = ArmWork::new(e, ops, true);
        std::thread::scope(|s| {
            for t in 0..6usize {
                let (w, seen) = (&w, &seen);
                s.spawn(move || {
                    if t == 0 {
                        w.run_all();
                    }
                    for k in 0..N as usize {
                        let k = (k * 7 + t * 31 + round) % N as usize;
                        w.need(w.part_of(k));
                        let p = w.fresh()[k];
                        assert!(seen.lock().unwrap().iter().any(|o| o.page == p));
                    }
                });
            }
        });
        let mut pages: Vec<u32> = seen.lock().unwrap().iter().map(|o| o.page.page).collect();
        pages.sort_unstable();
        assert_eq!(pages, (0..N).collect::<Vec<_>>());
    }
}

/// A protect that panics on one thread is a panic of every wait, not a hang;
/// a release that unwinds leaves every part done.
#[test]
fn vk_cpu_p99_a_panic_in_a_part_reaches_the_waits() {
    struct Bad;
    impl victory_mem::engine::Protector for Bad {
        fn protect(&self, ops: &[GuardOp]) {
            assert!(ops.iter().all(|o| o.page != page(9)), "bad page");
        }
    }
    let (e, ops) = fresh(40, Box::new(Bad));
    let w = ArmWork::new(e, ops, true);
    let run = |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    while run(&|| w.run_all()).is_err() {}
    assert!(run(&|| w.need(0)).is_err());
    w.abandon();
    for p in &w.parts {
        assert_eq!(p.load(Ordering::Relaxed), DONE);
    }
}

/// A release's new pages guarded and copied, at 8 us a protect: `vk-arm`
/// alone against shared. `one at a time`: the OS lets one protect run at once
/// (the worst case; how far Windows runs them side by side is not known
/// here). `busy`: a spinning thread a processor.
#[test]
#[ignore]
fn vk_cpu_p99_bench_arm_help() {
    /// Microseconds a protect, and the lock of `one at a time`.
    struct Os(u64, Option<Mutex<()>>);
    impl victory_mem::engine::Protector for Os {
        fn protect(&self, ops: &[GuardOp]) {
            for _ in ops {
                let _one = self.1.as_ref().map(|m| m.lock().unwrap());
                let t = Instant::now();
                while t.elapsed() < Duration::from_micros(self.0) {
                    std::hint::spin_loop();
                }
            }
        }
    }
    let src = vec![1u8; 300 * PAGE as usize];
    let mut dst = vec![0u8; src.len()];
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut time = |n: u32, vp_us: u64, one: bool, help: bool| {
        let mut us: Vec<f64> = (0..40)
            .map(|_| {
                let (e, ops) = fresh(n, Box::new(Os(vp_us, one.then(Mutex::default))));
                std::thread::sleep(Duration::from_micros(300));
                let t = Instant::now();
                let work = Arc::new(ArmWork::new(e, ops, help));
                let ticket = super::super::arm_async::post_for_bench(&work);
                let to = dst.as_mut_ptr() as usize;
                let shares = if n < 8 { 1 } else { 24.min(n as usize) };
                let src = &src;
                super::super::claim_pool::run(shares, |s, of| {
                    let step = (n as usize).div_ceil(of);
                    for k in (s * step)..((s + 1) * step).min(n as usize) {
                        let at = k * PAGE as usize;
                        ticket.wait_fresh(work.fresh()[k]);
                        let from = &src[at..][..PAGE as usize];
                        // SAFETY: each page of `dst` is one share's.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                from.as_ptr(),
                                (to + at) as *mut u8,
                                from.len(),
                            )
                        };
                    }
                });
                drop(ticket);
                t.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        us.sort_by(f64::total_cmp);
        [us[20], us[38]]
    };
    for busy in [0, cores] {
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..busy {
                s.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        std::hint::spin_loop();
                    }
                });
            }
            for n in [1u32, 4, 16, 64, 300] {
                let bare = time(n, 0, false, true);
                println!("busy {busy}, {n} pages, protects that take no time: {bare:.0?} us");
                for one in [false, true] {
                    let (alone, shared) = (time(n, 8, one, false), time(n, 8, one, true));
                    println!(
                        "busy {busy}, {n} pages, one at a time {one}: vk-arm alone \
                         {alone:.0?} us, shared {shared:.0?} us (p50, p95)"
                    );
                }
            }
            stop.store(true, Ordering::Relaxed);
        });
    }
}

/// Re-arms shared by the helper and a wait, 8 us an op: the wait from the front
/// (the helper's way) against [`ArmWork::need_all`]. `late`: the wait begins
/// that many us after the helper was asked (the binds and the copy plan).
#[test]
#[ignore]
fn vk_cpu_p99_bench_rearm_wait() {
    struct Os;
    impl victory_mem::engine::Protector for Os {
        fn protect(&self, ops: &[GuardOp]) {
            let t = Instant::now();
            while t.elapsed() < Duration::from_micros(8 * ops.len() as u64) {
                std::hint::spin_loop();
            }
        }
    }
    for n in [40u32, 100, 200, 400] {
        for late in [0u64, 100] {
            let time = |front: bool| {
                let mut us: Vec<f64> = (0..200)
                    .map(|_| {
                        let e = Arc::new(Engine::new(Range::new(BASE, PAGE)));
                        e.set_protector(Box::new(Os));
                        let work = Arc::new(ArmWork::new(e, ArmOps::for_tests(ops(n)), true));
                        std::thread::sleep(Duration::from_micros(300));
                        let t = Instant::now();
                        let ticket = super::super::arm_async::post_for_bench(&work);
                        while t.elapsed() < Duration::from_micros(late) {
                            std::hint::spin_loop();
                        }
                        let t = Instant::now();
                        if front {
                            work.rearm_parts().for_each(|i| work.need(i));
                        } else {
                            work.need_all(work.rearm_parts());
                        }
                        let us = t.elapsed().as_secs_f64() * 1e6;
                        drop(ticket);
                        us
                    })
                    .collect();
                us.sort_by(f64::total_cmp);
                [us[100], us[190]]
            };
            let (front, back) = (time(true), time(false));
            println!(
                "bench {n} re-arms, waited for after {late} us: from the front {front:.0?} us, \
                 the free ones from the back {back:.0?} us (p50, p95)"
            );
        }
    }
}

fn ops(n: u32) -> Vec<GuardOp> {
    let op = |k| GuardOp {
        page: page(k),
        units: 0xffff,
        to: Protect::WriteGuard,
    };
    (0..n).map(op).collect()
}

/// A wait for several parts leaves the helper the first ones: it does the free
/// ones from the back, each op once.
#[test]
fn vk_cpu_p99_a_wait_for_all_begins_at_the_other_end() {
    const N: u32 = 3 * p99::ARM_RUN_MAX as u32;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let e = Arc::new(Engine::new(Range::new(BASE, PAGE)));
    e.set_protector(Box::new(Rec(seen.clone())));
    let w = ArmWork::new(e, ArmOps::for_tests(ops(N)).joined(true), true);
    assert_eq!(w.rearm_parts(), 0..3);
    w.need_all(1..3);
    let pages: Vec<u32> = seen.lock().unwrap().iter().map(|o| o.page.page).collect();
    let c = p99::ARM_RUN_MAX as u32;
    assert_eq!(pages, (2 * c..3 * c).chain(c..2 * c).collect::<Vec<_>>());
    std::thread::scope(|s| {
        s.spawn(|| w.run_all());
        w.need_all(w.all_parts());
        assert_eq!(seen.lock().unwrap().len() as u32, N);
    });
    assert_eq!(seen.lock().unwrap().len() as u32, N);
}
