//! [`super::wakes`] on the card: who waits is woken as soon as before, held
//! work goes on, and how many looks it takes.

use std::time::{Duration, Instant};

use super::wakes::{FORCE, looks};
use super::*;

/// A submitter whose watcher coalesces, or not.
fn rig_with_watch(k: &'static crate::testkit::Kit, on: bool) -> Rig {
    FORCE.store(1 + u8::from(on), Ordering::Relaxed);
    let r = rig(k);
    FORCE.store(0, Ordering::Relaxed);
    r
}

/// `n` fills of `queue`'s part of `buf`, one behind the other.
fn fills(
    d: &ash::Device,
    buf: vk::Buffer,
    queue: u64,
    n: usize,
) -> impl Fn(vk::CommandBuffer) + '_ {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let fill = (S::ALL_TRANSFER, A::TRANSFER_WRITE);
    move |cb| {
        for _ in 0..n {
            barrier(d, cb, fill, fill);
            // SAFETY: recording; `buf` is the caller's, to the end.
            unsafe { d.cmd_fill_buffer(cb, buf, queue * PART, PART, 7) };
        }
    }
}

/// Each queue's part of the buffer that is filled.
const PART: u64 = 8 << 20;

fn big(dev: &Device) -> crate::device::Buf {
    dev.buffer(
        2 * PART,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .unwrap()
}

/// Work that becomes held while the watcher sleeps past values: behind another
/// queue's store, and behind a store of the CPU's that nobody tells it of.
#[test]
fn vk_gpu_held_work_goes_on_while_the_watcher_sleeps_past_values() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let buf = big(dev);
    for on in [true, false] {
        let r = rig_with_watch(k, on);
        assert_eq!(r.s.sh.wakes.on(), on);
        let work = fills(&dev.device, buf.buffer, 0, 40);
        let none: &dyn Fn(vk::CommandBuffer) = &|_| {};
        for round in 1..=20u64 {
            // Lists with no fence among them: the watcher sleeps to their end.
            for _ in 0..4 {
                let l = r.list(dev, vec![(None, vec![], &work)]);
                r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
            }
            std::thread::sleep(Duration::from_micros(200));
            let (address, _) = r.at(3);
            let wait = ValueWait {
                address,
                comparison: 3,
                reference: round,
                wide: false,
            };
            let l = r.list_on(dev, QueueKind::Compute, vec![(Some(wait), vec![], none)]);
            let e = r.s.submit(dev, QueueKind::Compute, vec![l], 0).unwrap();
            assert!(r.s.sh.held_now[1].load(Ordering::Acquire), "it is held");
            r.set(3, round as u32);
            let t = Instant::now();
            assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
            assert!(
                t.elapsed() < Duration::from_millis(500),
                "{:?}",
                t.elapsed()
            );
        }
        r.end(dev);
    }
    dev.free(&buf);
    k.vvl_check().unwrap();
}

/// A frame of 8 flushes of 5 lists, on two queues, with a fence behind every
/// second flush and a thread that waits for it. Every wait ends; prints the
/// watcher's looks a frame and how long after the value the waiter ran.
#[test]
fn vk_gpu_fence_waiters_are_woken_past_the_lists_between() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let buf = big(dev);
    const FRAMES: u64 = 150;
    let mut seen = [Vec::new(), Vec::new()];
    let mut late = [Vec::new(), Vec::new()];
    for on in [true, false, false, true] {
        let r = rig_with_watch(k, on);
        let f = [r.slab.take(0).unwrap(), r.slab.take(0).unwrap()];
        let work = [0, 1].map(|q| fills(&dev.device, buf.buffer, q, 12));
        let mut n = [0u64; 2];
        let mut last = GpuEpoch::default();
        let from = looks();
        for frame in 0..FRAMES {
            for flush in 0..8usize {
                let qi = usize::from(flush % 4 == 3);
                let kind = [QueueKind::Graphics, QueueKind::Compute][qi];
                for _ in 0..5 {
                    let l = r.list_on(dev, kind, vec![(None, vec![], &work[qi])]);
                    r.s.submit(dev, kind, vec![l], 0).unwrap();
                }
                if flush % 2 == 1 {
                    n[qi] += 1;
                    last = r.s.signal_title_fence(dev, kind, &f[qi], n[qi]).unwrap();
                }
            }
            // The title's thread for the frame's last fence.
            let (tx, rx) = std::sync::mpsc::channel();
            let slot = f[1];
            let value = n[1];
            r.s.on_completion_fn(
                &slot,
                value,
                Box::new(move || tx.send(Instant::now()).unwrap()),
            );
            while slot.value() < value {
                std::hint::spin_loop();
            }
            let there = Instant::now();
            let ran = rx.recv_timeout(Duration::from_secs(5)).expect("woken");
            if frame > 20 {
                let us = ran.saturating_duration_since(there).as_secs_f64() * 1e6;
                late[usize::from(on)].push(us);
            }
        }
        seen[usize::from(on)].push((looks() - from) as f64 / FRAMES as f64);
        assert!(r.h.wait_epoch(last, 5 * SECOND).unwrap());
        for s in f {
            r.slab.give_back(s, last, r.s.retire());
        }
        r.end(dev);
    }
    for (on, (seen, late)) in seen.iter().zip(&mut late).enumerate() {
        late.sort_by(f64::total_cmp);
        let at = |q: f64| late[(late.len() as f64 * q) as usize];
        eprintln!(
            "coalesce={on}: looks a frame {seen:.1?}; a waiter runs {:.0} us (p50) {:.0} us (p99) after its value",
            at(0.5),
            at(0.99)
        );
    }
    dev.free(&buf);
    k.vvl_check().unwrap();
}
