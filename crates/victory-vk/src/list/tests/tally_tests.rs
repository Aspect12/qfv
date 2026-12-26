//! What the recorder's counters cost threads that record at the same time.

use std::time::{Duration, Instant};

use super::super::tally::tests::ONE;
use super::*;

/// The time a barrier and the copy behind it take to record, on one thread
/// and on four at once, with one set of counters and with a set for each
/// thread. Prints; asserts nothing about time.
#[test]
fn vk_gpu_p99_bench_recording_threads() {
    const CALLS: u32 = 2000;
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
    let buf = dev
        .buffer(4096, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        .unwrap();
    let w = world(dev, "tally");
    let uav = ConsoleBarrier::Uav {
        image: None,
        buffer: None,
    };
    let record = |until: Instant| {
        let (mut ns, mut n) = (0u64, 0u64);
        while Instant::now() < until {
            let mut r = w.recorder(dev);
            let t = Instant::now();
            for _ in 0..CALLS {
                r.barrier_scoped(&[uav], false);
                r.copy_buffer((buf.buffer, 0), (buf.buffer, 2048), 256);
            }
            ns += t.elapsed().as_nanos() as u64;
            n += u64::from(CALLS);
            // (Dropped: never submitted.)
        }
        ns as f64 / n as f64
    };
    let run = |threads: usize| {
        let until = Instant::now() + Duration::from_millis(400);
        std::thread::scope(|s| {
            let all: Vec<_> = (0..threads).map(|_| s.spawn(|| record(until))).collect();
            let sum: f64 = all.into_iter().map(|t| t.join().unwrap()).sum();
            sum / threads as f64
        })
    };
    run(4);
    for threads in [1, 4] {
        // In turns, the best of each.
        let (mut one, mut own) = (f64::MAX, f64::MAX);
        for _ in 0..5 {
            ONE.store(true, Ordering::Relaxed);
            one = one.min(run(threads));
            ONE.store(false, Ordering::Relaxed);
            own = own.min(run(threads));
        }
        eprintln!(
            "{threads} recording: {one:.0} ns a barrier and copy with shared counters, {own:.0} with each thread's own"
        );
    }
    dev.free(&buf);
}
