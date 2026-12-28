//! What a steady pump takes from the heap (`*_bench`, by name with
//! `--ignored --nocapture`; the first says what must stay at nothing).

use super::*;
use crate::submit::alloc_count::{all, counted};

/// 300 looks a frame with nothing passed cost no memory at all, and those that
/// find work keep their lists' memory; what passed runs in its order, what did
/// not stays in its.
#[test]
fn a_look_at_the_retire_queue_takes_no_memory() {
    let retire = Retire::new();
    let ran = Arc::new(Mutex::new(Vec::with_capacity(4096)));
    let push = |v: u64| {
        let ran = ran.clone();
        let f = Box::new(move || lock(&ran).push(v));
        // Every third waits a round longer.
        retire.after(GpuEpoch([v + 48 * u64::from(v % 3 == 0), 0, 0]), f);
    };
    let mut want: Vec<u64> = Vec::new();
    let mut left: Vec<u64> = Vec::new();
    for round in 0..20u64 {
        let new = round * 48..(round + 1) * 48;
        new.clone().for_each(push);
        let (_, idle) =
            counted(|| (0..50).for_each(|_| assert_eq!(retire.reached(GpuEpoch::default()), 0)));
        let (n, looked) = counted(|| retire.reached(GpuEpoch([new.end - 1, 0, 0])));
        left.extend(new.clone());
        let passed = |v: &u64| v + 48 * u64::from(v % 3 == 0) < new.end;
        assert_eq!(n, left.iter().filter(|v| passed(v)).count());
        want.extend(left.iter().filter(|v| passed(v)));
        left.retain(|v| !passed(v));
        assert_eq!(retire.pending(), left.len());
        if round > 2 {
            assert_eq!((idle.allocs, looked.allocs), (0, 0));
        }
    }
    assert_eq!(*lock(&ran), want);
}

/// A closure may put another one in, and may look itself.
#[test]
fn a_retired_closure_may_use_the_queue() {
    let retire = Arc::new(Retire::new());
    let ran = Arc::new(AtomicU64::new(0));
    let (r, n) = (retire.clone(), ran.clone());
    retire.after(
        GpuEpoch([1, 0, 0]),
        Box::new(move || {
            let n2 = n.clone();
            r.after(
                GpuEpoch([1, 0, 0]),
                Box::new(move || _ = n2.fetch_add(1, Ordering::Relaxed)),
            );
            assert_eq!(r.reached(GpuEpoch([1, 0, 0])), 1);
            n.fetch_add(10, Ordering::Relaxed);
        }),
    );
    assert_eq!(retire.reached(GpuEpoch([1, 0, 0])), 1);
    assert_eq!((ran.load(Ordering::Relaxed), retire.pending()), (11, 0));
}

/// `cargo test --release ... retire_queue_bench -- --ignored --nocapture`
#[test]
#[ignore]
fn retire_queue_bench() {
    for waiting in [0u64, 40, 120] {
        let retire = Retire::new();
        for v in 0..waiting {
            retire.after(GpuEpoch([1 + v, 0, 0]), Box::new(|| {}));
        }
        let mut best = f64::MAX;
        let mut n = Default::default();
        for _ in 0..30 {
            let t = std::time::Instant::now();
            (_, n) = counted(|| {
                for _ in 0..1000 {
                    std::hint::black_box(retire.reached(GpuEpoch::default()));
                }
            });
            best = best.min(t.elapsed().as_nanos() as f64 / 1000.0);
        }
        eprintln!(
            "bench retire: {waiting} waiting, none passed: {best:.0} ns, {:.2} blocks, {:.0} bytes a look",
            n.allocs as f64 / 1000.0,
            n.bytes as f64 / 1000.0
        );
    }
}

/// Four lists and two signals a pump, one after another.
#[test]
#[ignore]
fn vk_gpu_pump_allocs_bench() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let r = rig(k);
    let (f, g) = (r.slab.take(0).unwrap(), r.slab.take(0).unwrap());
    let none: &dyn Fn(vk::CommandBuffer) = &|_| {};
    let execs: Vec<Executable> = (0..4)
        .map(|_| {
            r.s.executable(r.list(dev, vec![(None, vec![], none)]), None)
        })
        .collect();
    const N: u64 = 400;
    for round in 0..4u64 {
        let c0 = all();
        let mut own = crate::submit::alloc_count::Counts::default();
        let mut ns = 0;
        for i in 0..N {
            let v = round * N + i + 1;
            let lists = execs.iter().map(|e| (e.clone(), v)).collect();
            let t = std::time::Instant::now();
            let ((_, sigs), n) = counted(|| {
                r.s.execute_batches_then_signal(
                    dev,
                    QueueKind::Graphics,
                    lists,
                    0,
                    &[(f, v), (g, v)],
                )
                .unwrap()
            });
            ns += t.elapsed().as_nanos() as u64;
            own.allocs += n.allocs;
            own.bytes += n.bytes;
            assert!(r.h.wait_epoch(sigs[1], 5 * SECOND).unwrap());
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        let c = all() - c0;
        let per = |n: u64| n as f64 / N as f64;
        eprintln!(
            "bench pump: {:.1} blocks, {:.0} bytes a call on its thread; {:.1} blocks, {:.0} bytes, {:.1} freed by another thread in all; {:.1} us a call",
            per(own.allocs),
            per(own.bytes),
            per(c.allocs),
            per(c.bytes),
            per(c.away),
            per(ns) / 1000.0
        );
    }
    drop(execs);
    r.end(dev);
    k.vvl_check().unwrap();
}
