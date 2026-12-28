//! `mem::sparse::fill_lane` on the card, with the binds' queue held shut by a
//! gate as WDDM holds it with a large bind.

use super::*;
use crate::mem::release::tests as rt;
use crate::mem::sparse::{POOL_BASE, fill_lane};
use victory_mem::{PAGE, Range};

fn force(on: bool) {
    fill_lane::FORCE.store(1 + u8::from(on), Ordering::Relaxed);
}

/// Everything handed to the binds' queue from now on waits for `gate`'s `v`.
fn shut(dev: &crate::device::Device, gate: &Timeline, v: u64) {
    let w = [sem(gate.semaphore, v)];
    let info = [vk::SubmitInfo2::default().wait_semaphore_infos(&w)];
    let _q = dev.bind_queue.lock().unwrap();
    // SAFETY: the binds' queue under its lock; the gate outlives the wait.
    unsafe {
        dev.device
            .queue_submit2(dev.queues.binds.unwrap(), &info, vk::Fence::null())
    }
    .unwrap();
}

fn open(dev: &crate::device::Device, gate: &Timeline, v: u64) {
    let si = vk::SemaphoreSignalInfo::default()
        .semaphore(gate.semaphore)
        .value(v);
    // SAFETY: the test's own timeline, signalled upward.
    unsafe { dev.device.signal_semaphore(&si) }.unwrap();
}

/// With the bind held, the fills are on the card already; the lists wait for the
/// bind, and read the pages' bytes and a later push over them. Off: the same
/// bytes, and nothing goes ahead.
#[test]
fn vk_gpu_w15c_fills_run_while_the_bind_lands() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let d = &dev.device;
    if dev.queues.binds.is_none() || dev.queues.ring.is_none() {
        eprintln!("note: no bind or ring queue here; nothing to test");
        return;
    }
    const N: u64 = 100;
    let mr = rt::Rig::new(k, 97, rt::RING, false);
    let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
    let r = rig_with(k, Some(mem), None);
    let back = dev
        .buffer_copy_lane(
            N * PAGE,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .unwrap();
    let pool = mr.pool_buffer();
    let gate = Timeline::new(dev).unwrap();
    for (turn, on) in [true, false, true].into_iter().enumerate() {
        force(on);
        let turn = turn as u64;
        let first = turn * 1000;
        for n in 0..N {
            mr.page_at(first + n, (first + n) as u32, (turn * 50 + n) as u8);
        }
        let from = mr.va(first);
        let copy = |cb: vk::CommandBuffer| {
            let region = [vk::BufferCopy {
                src_offset: from - POOL_BASE,
                dst_offset: 0,
                size: N * PAGE,
            }];
            // SAFETY: recording; the pool and the test's buffer.
            unsafe { d.cmd_copy_buffer(cb, pool, back.buffer, &region) };
            dev.host_read_barrier(cb);
        };
        let run = |queue| {
            let mut l = r.list(dev, vec![(None, vec![], &copy)]);
            l.named = vec![Range::new(from, N * PAGE)];
            r.s.submit(dev, queue, vec![l], 0).unwrap()
        };
        let want = |v: &dyn Fn(u64) -> u8| -> Vec<u8> {
            (0..N)
                .flat_map(|n| rt::pattern(v(n), PAGE as usize))
                .collect()
        };
        let got = || {
            // SAFETY: mapped, written by the list that ended.
            unsafe { std::slice::from_raw_parts(back.mapped, (N * PAGE) as usize) }.to_vec()
        };
        shut(dev, &gate, turn + 1);
        let ring0 = lock(&r.s.sh.st).ring_tx;
        let e = run(QueueKind::Graphics);
        let ring1 = lock(&r.s.sh.st).ring_tx;
        assert_eq!(ring1 - ring0, u64::from(on), "fills on the ring's lane");
        if on {
            let tl = r.s.sh.ring_tl.as_ref().unwrap();
            assert!(tl.wait(dev, ring1, 5 * SECOND).unwrap(), "held by the bind");
        }
        assert!(
            !r.h.wait_epoch(e, 20_000_000).unwrap(),
            "the lists wait for the bind"
        );
        open(dev, &gate, turn + 1);
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        assert!(
            got() == want(&|n| (turn * 50 + n) as u8),
            "the pages' bytes"
        );
        // From the other queue, with nothing newly backed.
        let e = run(QueueKind::Compute);
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        assert!(got() == want(&|n| (turn * 50 + n) as u8), "seen by compute");
        assert_eq!(lock(&r.s.sh.st).ring_tx, ring1, "no more fills");
    }
    fill_lane::FORCE.store(0, Ordering::Relaxed);
    r.end(dev);
    dev.free(&back);
    mr.finish();
    k.vvl_check().unwrap();
}

/// What a burst of new pages costs from the submit to its list's end, when its
/// bind takes 20 ms: run by name with `--ignored --nocapture`.
#[test]
#[ignore]
fn vk_gpu_w15c_burst_behind_a_slow_bind_bench() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    if dev.queues.binds.is_none() || dev.queues.ring.is_none() {
        return;
    }
    const N: u64 = 2000;
    let mr = rt::Rig::new(k, 97, (32 << 20, 8), false);
    let mem = MemRelease::new(mr.engine.clone(), mr.staging.clone(), mr.pool.clone());
    let r = rig_with(k, Some(mem), None);
    let gate = Timeline::new(dev).unwrap();
    let mut ms = [Vec::new(), Vec::new()];
    let bytes = rt::pattern(7, PAGE as usize);
    // (The first of each warms the card up and is left out.)
    for turn in 0..10u64 {
        let on = turn % 2 == 0;
        force(on);
        let first = turn * N;
        for n in 0..N {
            let p = mr.phys((first + n) as u32);
            mr.bytes.put(p, bytes.clone());
            mr.engine.map(mr.va(first + n), p);
        }
        shut(dev, &gate, turn + 1);
        let none: &dyn Fn(vk::CommandBuffer) = &|_| {};
        let mut l = r.list(dev, vec![(None, vec![], none)]);
        l.named = vec![Range::new(mr.va(first), N * PAGE)];
        let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        let bind = lock(&r.s.sh.st).bind_tx;
        open(dev, &gate, turn + 1);
        let tl = r.s.sh.bind_tl.as_ref().unwrap();
        assert!(tl.wait(dev, bind, 5 * SECOND).unwrap());
        let t = std::time::Instant::now();
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        if turn > 1 {
            ms[usize::from(on)].push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    eprintln!(
        "{N} pages, from the bind's landing to the list's end: off {:.2?} ms, on {:.2?} ms",
        ms[0], ms[1]
    );
    fill_lane::FORCE.store(0, Ordering::Relaxed);
    r.end(dev);
    mr.finish();
}
