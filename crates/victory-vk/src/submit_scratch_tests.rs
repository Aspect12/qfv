use super::*;
use crate::submit::Timeline;
use crate::testkit::Kit;

/// Pools used, submitted and given back over and over, with the thread and
/// without: each take gives a pool that nobody else has, in the family asked
/// for, and its buffers record and run. The thread's come begun. No validation
/// message.
#[test]
fn vk_gpu_p99_scratch_pools_come_back_ready() {
    let Some(k) = Kit::for_test() else { return };
    let d = &k.dev.device;
    let queues = [
        (k.dev.queues.graphics, k.dev.queues.family),
        (k.dev.queues.transfer, k.dev.queues.transfer_family),
    ];
    for ahead in [false, true] {
        let pools = ScratchPools::with(DevRef::Static(&k.dev), ahead);
        let t = Timeline::new(&k.dev).unwrap();
        let mut begun = 0;
        for round in 1..=60u64 {
            let (queue, family) = queues[round as usize % 2];
            let mut s = pools.take(family).unwrap();
            // Two at once are never the same.
            let other = pools.take(family).unwrap();
            assert!(s.family == family && s.pool != other.pool);
            pools.give_back(other);
            begun += s.ready;
            let n = 1 + round as usize % 6;
            let cbs: Vec<_> = (0..n)
                .map(|_| {
                    let cb = s.next(d).unwrap();
                    // SAFETY: recording.
                    unsafe { d.end_command_buffer(cb) }.unwrap();
                    vk::CommandBufferSubmitInfo::default().command_buffer(cb)
                })
                .collect();
            let signal = [vk::SemaphoreSubmitInfo::default()
                .semaphore(t.semaphore)
                .value(round)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
            let info = [vk::SubmitInfo2::default()
                .command_buffer_infos(&cbs)
                .signal_semaphore_infos(&signal)];
            {
                let _t = lock(&k.dev.transfer_queue);
                // SAFETY: ended buffers of the queue's family; no submitter
                // uses the graphics queue here, and the other is locked.
                unsafe { d.queue_submit2(queue, &info, vk::Fence::null()) }.unwrap();
            }
            assert!(t.wait(&k.dev, round, 5_000_000_000).unwrap());
            pools.give_back(s);
            if ahead {
                // (The thread gets to it.)
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert_eq!(begun > 0, ahead, "{begun} begun ahead");
        pools.destroy();
        t.destroy(&k.dev);
    }
    k.vvl_check().unwrap();
}

/// What a release does with its pool before its first command: the take and two
/// begins, with the pool reset there and ahead. Release build,
/// `vk_gpu_p99_bench_scratch --ignored --nocapture`.
#[test]
#[ignore]
fn vk_gpu_p99_bench_scratch() {
    let Some(k) = Kit::for_test() else { return };
    let d = &k.dev.device;
    let family = k.dev.queues.family;
    for ahead in [false, true] {
        let pools = ScratchPools::with(DevRef::Static(&k.dev), ahead);
        let mut us: Vec<f64> = (0..2000)
            .map(|_| {
                let t = std::time::Instant::now();
                let mut s = pools.take(family).unwrap();
                let cbs = [s.next(d).unwrap(), s.next(d).unwrap()];
                let us = t.elapsed().as_secs_f64() * 1e6;
                for cb in cbs {
                    for _ in 0..40 {
                        let b = [vk::MemoryBarrier2::default()];
                        let dep = vk::DependencyInfo::default().memory_barriers(&b);
                        // SAFETY: recording.
                        unsafe { d.cmd_pipeline_barrier2(cb, &dep) };
                    }
                    // SAFETY: recording; never submitted.
                    unsafe { d.end_command_buffer(cb) }.unwrap();
                }
                pools.give_back(s);
                std::thread::sleep(std::time::Duration::from_micros(200));
                us
            })
            .collect();
        us.sort_by(f64::total_cmp);
        println!(
            "bench a release's pool, ahead {ahead}: {:.1} us, p95 {:.1}, p99 {:.1}",
            us[1000], us[1900], us[1980]
        );
        pools.destroy();
    }
}
