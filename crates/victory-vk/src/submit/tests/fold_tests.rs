//! [`super::fold`] and the sampled stamps on the card: the same results with
//! each on and off, and what each saves (`*_bench`, run by name with
//! `--ignored --nocapture`).

use super::fold::{counts, set_signal_fold, set_skip_empty_prelude};
use super::*;
use crate::submit_busy::tests::FORCE_SAMPLE;

/// `VICTORY_VK_BUSY_STAMPS_SAMPLE` for the next rig.
fn rig_sampled(k: &'static crate::testkit::Kit, every: u64) -> Rig {
    FORCE_SAMPLE.store(every, Ordering::Relaxed);
    let r = rig(k);
    FORCE_SAMPLE.store(u64::MAX, Ordering::Relaxed);
    r
}

fn sent() -> [u64; 4] {
    std::array::from_fn(|k| QSUB_COUNT[0][k].load(Ordering::Relaxed))
}

fn write(r: &Rig, i: usize, value: u64) -> ValueWrite {
    let (address, gpu) = r.at(i);
    ValueWrite {
        address,
        gpu,
        value,
        wide: false,
    }
}

/// An empty prelude is left out, one with a fill in it is not, and compute waits
/// only for the latter.
#[test]
fn vk_gpu_empty_preludes_are_left_out_and_order_stays() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let r = rig(k);
    let none: &dyn Fn(vk::CommandBuffer) = &|_| {};
    for on in [true, false, true] {
        set_skip_empty_prelude(on);
        let c0 = counts();
        let v = 10 + u64::from(on);
        // Three infos: each list's value write keeps its own signal.
        let lists = (0..3)
            .map(|i| r.list(dev, vec![(None, vec![write(&r, 4, v + i)], none)]))
            .collect();
        let e = r.s.submit(dev, QueueKind::Graphics, lists, 0).unwrap();
        assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
        assert_eq!(r.get(4) as u64, v + 2, "the last list wrote last");
        let c1 = counts();
        let on = u64::from(on);
        assert_eq!((c1[0] - c0[0], c1[1] - c0[1]), (1 - on, on), "its prelude");
        assert_eq!(lock(&r.s.sh.st).prep_at[0].v, 0, "nothing wrote ahead");
    }
    // A fill ahead of the lists: the prelude goes, and compute waits for it.
    r.set(6, 5);
    r.prelude.add_buffer_zero(r.vals.buffer, 24, 4);
    let c0 = counts();
    let l = r.list(dev, vec![(None, vec![write(&r, 7, 1)], none)]);
    r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
    let waited = lock(&r.s.sh.st).prep_at[0];
    let l = r.list_on(
        dev,
        QueueKind::Compute,
        vec![(None, vec![write(&r, 8, 3)], none)],
    );
    let e = r.s.submit(dev, QueueKind::Compute, vec![l], 0).unwrap();
    assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
    assert!(waited.v > 0, "the prelude that wrote is told");
    assert_eq!((r.get(6), r.get(8)), (0, 3));
    let c1 = counts();
    assert_eq!((c1[0] - c0[0], c1[1] - c0[1]), (1, 1), "graphics' alone");
    r.end(dev);
    k.vvl_check().unwrap();
}

/// Signals behind a list, one of a slot twice, one that another queue waits
/// for and one behind a wait: all values arrive, with one command buffer a
/// run; and a list behind them sees none of its own work ahead of them.
#[test]
fn vk_gpu_signal_fold_stores_every_value_in_order() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let r = rig(k);
    let slots: Vec<FenceSlot> = (0..3).map(|_| r.slab.take(0).unwrap()).collect();
    let [f, g, h] = [slots[0], slots[1], slots[2]];
    let none: &dyn Fn(vk::CommandBuffer) = &|_| {};
    let mut last = None;
    for (round, on) in [true, false, true].into_iter().enumerate() {
        set_signal_fold(on);
        let v = 10 * (round as u64 + 1);
        r.s.wait_title_fence(QueueKind::Compute, &g, v).unwrap();
        let eh =
            r.s.signal_title_fence(dev, QueueKind::Compute, &h, v)
                .unwrap();
        // Signals go up; the last of `f` goes down again.
        let sigs = [(f, v), (g, v), (f, v + 5), (f, v + 1)];
        let (c0, q0) = (counts(), sent());
        let exec =
            r.s.executable(r.list(dev, vec![(None, vec![write(&r, 5, v)], none)]), None);
        let (_, es) =
            r.s.execute_batches_then_signal(dev, QueueKind::Graphics, vec![(exec, 1)], 0, &sigs)
                .unwrap();
        assert!(r.h.wait_epoch(es[3], 5 * SECOND).unwrap());
        assert_eq!((f.value(), g.value()), (v + 1, v));
        assert_eq!(r.get(5) as u64, v);
        assert!(r.h.wait_epoch(eh, 5 * SECOND).unwrap());
        assert_eq!(h.value(), v, "compute's wait for the middle one was met");
        let (c1, q1) = (counts(), sent());
        // Compute's own signal is one more.
        let cbs = c1[2] - c0[2];
        assert_eq!(c1[3] - c0[3], 5);
        assert_eq!(cbs, if on { 2 } else { 5 });
        if merge_infos() {
            assert_eq!(q1[1] - q0[1], if on { 1 } else { 5 }, "submit infos");
        }
        last = Some(eh);
    }
    for s in slots {
        r.slab.give_back(s, last.unwrap(), r.s.retire());
    }
    r.end(dev);
    k.vvl_check().unwrap();
}

/// A made-up frame: `calls` flushes of `lists` lists with `cbs` value writes'
/// worth of small dispatches, `sigs` signals behind each, then a present's
/// tick. Returns wall ns.
struct Load {
    calls: usize,
    lists: usize,
    /// 32 KiB fills a list.
    fills: usize,
    sigs: usize,
}

impl Load {
    fn frame(
        &self,
        r: &Rig,
        dev: &Device,
        big: vk::Buffer,
        f: &[FenceSlot],
        n: &mut u64,
    ) -> GpuEpoch {
        let d = &dev.device;
        let body = |cb: vk::CommandBuffer| {
            for i in 0..self.fills as u64 {
                // SAFETY: recording; `big` is the caller's, to the end.
                unsafe { d.cmd_fill_buffer(cb, big, (i % 64) << 15, 1 << 15, 7) };
            }
            full(d, cb);
        };
        let mut e = GpuEpoch::default();
        for _ in 0..self.calls {
            let lists = (0..self.lists)
                .map(|i| {
                    let l = r.list(dev, vec![(None, vec![], &body)]);
                    // Its own call: a merge barrier each.
                    (r.s.executable(l, None), i as u64 + 1)
                })
                .collect();
            let sigs: Vec<(FenceSlot, u64)> = (0..self.sigs)
                .map(|i| {
                    *n += 1;
                    (f[i % f.len()], *n)
                })
                .collect();
            let (el, es) =
                r.s.execute_batches_then_signal(dev, QueueKind::Graphics, lists, 0, &sigs)
                    .unwrap();
            e = es.last().copied().unwrap_or(el);
        }
        if let Some(b) = &r.s.sh.busy {
            b.frame();
        }
        e
    }
}

fn full(d: &ash::Device, cb: vk::CommandBuffer) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    barrier(
        d,
        cb,
        (S::ALL_COMMANDS, A::MEMORY_WRITE),
        (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE),
    );
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn big(dev: &Device) -> crate::device::Buf {
    dev.buffer(
        64 << 20,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .unwrap()
}

/// The card's time (ms) for one frame of `load`, with nothing else on it: a
/// gate holds the queue until the whole frame is submitted, and timestamps
/// stand at its two ends.
fn card_ms(
    r: &Rig,
    dev: &Device,
    load: &Load,
    buf: vk::Buffer,
    f: &[FenceSlot],
    n: &mut u64,
) -> f64 {
    let d = &dev.device;
    let ci = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(2);
    // SAFETY: a pool of ours, used by the two lists below, waited for.
    let pool = unsafe { d.create_query_pool(&ci, None) }.unwrap();
    unsafe { d.reset_query_pool(pool, 0, 2) };
    let stamp = |i: u32| {
        move |cb: vk::CommandBuffer| unsafe {
            d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, pool, i)
        }
    };
    // Some 5 ms of fills first, so the card is behind the submits.
    let wall = |cb: vk::CommandBuffer| {
        for _ in 0..60 {
            unsafe { d.cmd_fill_buffer(cb, buf, 0, vk::WHOLE_SIZE, 1) };
            full(d, cb);
        }
        stamp(0)(cb);
    };
    let l = r.list(dev, vec![(None, vec![], &wall)]);
    r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
    load.frame(r, dev, buf, f, n);
    let end = stamp(1);
    let l = r.list(dev, vec![(None, vec![], &end)]);
    let e = r.s.submit(dev, QueueKind::Graphics, vec![l], 0).unwrap();
    assert!(r.h.wait_epoch(e, 5 * SECOND).unwrap());
    let mut t = [0u64; 2];
    // SAFETY: both landed (waited above); nothing uses the pool any more.
    unsafe {
        d.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64)
            .unwrap();
        d.destroy_query_pool(pool, None);
    }
    (t[1] - t[0]) as f64 * f64::from(dev.props.limits.timestamp_period) / 1e6
}

/// Stamps, preludes and signals on the card: a frame of 18 calls of 4 lists and a signal
/// each (and 3 signals), by what is on. Medians, the cases taken in turn.
#[test]
#[ignore]
fn vk_gpu_w8a_card_time_bench() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let buf = big(dev);
    for sigs in [1, 3] {
        let load = Load {
            calls: 18,
            lists: 4,
            fills: 2,
            sigs,
        };
        // (name, stamps one frame in, no empty preludes, fold)
        let cases = [
            ("as before: stamps every frame", 1, false, false),
            ("no stamps", 0, false, false),
            ("no stamps, no empty preludes", 0, true, false),
            ("no stamps, signals folded", 0, false, true),
            ("no stamps, both", 0, true, true),
        ];
        let mut ms = vec![Vec::new(); cases.len()];
        for every in [1, 0] {
            let r = rig_sampled(k, every);
            let f: Vec<FenceSlot> = (0..3).map(|_| r.slab.take(0).unwrap()).collect();
            let mut n = 0;
            for round in 0..60 {
                for (i, c) in cases.iter().enumerate().filter(|(_, c)| c.1 == every) {
                    set_skip_empty_prelude(c.2);
                    set_signal_fold(c.3);
                    let t = card_ms(&r, dev, &load, buf.buffer, &f, &mut n);
                    if round >= 5 {
                        ms[i].push(t);
                    }
                }
            }
            r.end(dev);
        }
        for (c, v) in cases.iter().zip(&mut ms) {
            eprintln!(
                "18 calls, {sigs} signals each: {:.3} ms  {}",
                median(v),
                c.0
            );
        }
    }
    dev.free(&buf);
}

/// Item 3's figure: the same frames, each stamped or one in 16. The share of
/// the wall time that the card is said to execute is the same.
#[test]
#[ignore]
fn vk_gpu_w8a_sampled_exec_time_bench() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let buf = big(dev);
    let load = Load {
        calls: 6,
        lists: 4,
        fills: 512,
        sigs: 1,
    };
    let mut said = Vec::new();
    // The first two runs warm the card's clocks up.
    for (run, every) in [1, 1, 1, 16, 1, 16, 1, 16].into_iter().enumerate() {
        let r = rig_sampled(k, every);
        let f: Vec<FenceSlot> = (0..3).map(|_| r.slab.take(0).unwrap()).collect();
        let mut n = 0;
        let mut at = (0, std::time::Instant::now());
        let mut epochs = std::collections::VecDeque::new();
        for frame in 0..500 {
            if frame == 100 {
                at = (
                    crate::submit_busy::card_exec_ns(),
                    std::time::Instant::now(),
                );
            }
            epochs.push_back(load.frame(&r, dev, buf.buffer, &f, &mut n));
            // One frame ahead at most, and a stretch with nothing.
            if epochs.len() > 1 {
                assert!(
                    r.h.wait_epoch(epochs.pop_front().unwrap(), 5 * SECOND)
                        .unwrap()
                );
            }
            if frame % 3 == 0 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let wall = at.1.elapsed().as_nanos() as f64;
        let exec = (crate::submit_busy::card_exec_ns() - at.0) as f64;
        eprintln!(
            "stamps one frame in {every:2}: executing {:.1}% of the time, {:.3} ms a frame; {}",
            100.0 * exec / wall,
            exec / 400.0 / 1e6,
            crate::submit_busy::report()
        );
        if run > 1 {
            said.push(exec / 400.0);
        }
        r.end(dev);
    }
    let part = |i: usize| said.iter().skip(i).step_by(2).sum::<f64>();
    let (all, some) = (part(0), part(1));
    eprintln!("sampled / whole: {:.3}", some / all);
    dev.free(&buf);
}
