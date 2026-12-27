//! What a value write costs the card: timestamps around a list of [`FRAME`]
//! steps, each some work and a title barrier, with and without a write between
//! them. By how the write is recorded, and as the recorder does it with
//! [`value_order`] off and on.

use super::*;

/// Value writes of a frame.
const FRAME: u32 = 78;

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

fn barrier(d: &ash::Device, cb: vk::CommandBuffer, (ss, sa, ds, da): Dep) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(ss)
        .src_access_mask(sa)
        .dst_stage_mask(ds)
        .dst_access_mask(da)];
    // SAFETY: recording outside a pass.
    unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
}

/// Prints the card's time a write; asserts nothing about time.
#[test]
fn vk_gpu_value_write_card_time() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let d = &dev.device;
    let w = world(dev, "value-write-bench");
    let count = counter_pipeline(&w);
    let to = dev
        .buffer(
            65536,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .unwrap();
    let ci = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(1024);
    // SAFETY: a valid create info; destroyed below.
    let pool = unsafe { d.create_query_pool(&ci, None) }.unwrap();
    let period = f64::from(dev.props.limits.timestamp_period);

    let title: Dep = (
        S::COMPUTE_SHADER,
        A::SHADER_WRITE,
        S::ALL_COMMANDS,
        A::MEMORY_READ | A::MEMORY_WRITE,
    );
    let pre: Dep = (
        S::ALL_COMMANDS,
        A::MEMORY_WRITE,
        S::TRANSFER,
        A::TRANSFER_WRITE,
    );
    let post: Dep = (
        S::TRANSFER,
        A::TRANSFER_WRITE,
        VALUE_READERS.0,
        VALUE_READERS.1,
    );
    let update = |cb, at: u64| {
        // SAFETY: recording outside a pass; in the buffer, aligned.
        unsafe { d.cmd_update_buffer(cb, to.buffer, at * 64, &at.to_le_bytes()) };
    };
    // Each: the commands from one dispatch to the next (`i`: the step).
    type Step<'a> = Box<dyn Fn(vk::CommandBuffer, u32) + 'a>;
    let steps: Vec<(&str, Step<'_>)> = vec![
        (
            "the title's barrier alone",
            Box::new(|cb, _| barrier(d, cb, title)),
        ),
        (
            "two barriers, no write",
            Box::new(|cb, _| {
                barrier(d, cb, merge_dep(Some(title), pre));
                barrier(d, cb, post);
            }),
        ),
        (
            "update, the title's barrier ahead of it",
            Box::new(|cb, i| {
                barrier(d, cb, merge_dep(Some(title), pre));
                update(cb, u64::from(i));
                barrier(d, cb, post);
            }),
        ),
        (
            "update, an ALL_COMMANDS mark before it (card time's)",
            Box::new(|cb, i| {
                barrier(d, cb, merge_dep(Some(title), pre));
                // SAFETY: slots reset by the caller, one a step.
                unsafe { d.cmd_write_timestamp2(cb, S::ALL_COMMANDS, pool, 8 + i) };
                update(cb, u64::from(i));
                barrier(d, cb, post);
            }),
        ),
        (
            "4 updates",
            Box::new(|cb, i| {
                barrier(d, cb, merge_dep(Some(title), pre));
                (0..4).for_each(|n| update(cb, u64::from(i * 4 + n)));
                barrier(d, cb, post);
            }),
        ),
        (
            "fill",
            Box::new(|cb, i| {
                barrier(d, cb, merge_dep(Some(title), pre));
                // SAFETY: as `update`.
                unsafe { d.cmd_fill_buffer(cb, to.buffer, u64::from(i) * 64, 4, i) };
                barrier(d, cb, post);
            }),
        ),
        (
            "update, barrier after it to compute only",
            Box::new(|cb, i| {
                barrier(d, cb, merge_dep(Some(title), pre));
                update(cb, u64::from(i));
                barrier(
                    d,
                    cb,
                    (
                        S::TRANSFER,
                        A::TRANSFER_WRITE,
                        S::COMPUTE_SHADER,
                        A::SHADER_READ,
                    ),
                );
            }),
        ),
        (
            "update, nothing after it",
            Box::new(|cb, i| {
                barrier(d, cb, merge_dep(Some(title), pre));
                update(cb, u64::from(i));
            }),
        ),
        (
            "compute store (ValueWriter)",
            Box::new(|cb, i| {
                let pre = (
                    S::ALL_COMMANDS,
                    A::MEMORY_WRITE,
                    S::COMPUTE_SHADER,
                    A::SHADER_WRITE,
                );
                barrier(d, cb, merge_dep(Some(title), pre));
                w.writer
                    .record(d, cb, to.address + u64::from(i) * 64, 7, true);
                barrier(
                    d,
                    cb,
                    (
                        S::COMPUTE_SHADER,
                        A::SHADER_WRITE,
                        VALUE_READERS.0,
                        VALUE_READERS.1,
                    ),
                );
            }),
        ),
    ];
    // Groups of the dispatch: next to nothing, and some 20 us.
    for side in [1u32, 64] {
        let mut best = vec![f64::MAX; steps.len()];
        for _ in 0..15 {
            for ((_, step), best) in steps.iter().zip(&mut best) {
                dev.once(|cb| {
                    // SAFETY: recording outside a pass; ours, all alive.
                    unsafe {
                        d.cmd_reset_query_pool(cb, pool, 0, 1024);
                        d.cmd_write_timestamp2(cb, S::ALL_COMMANDS, pool, 0);
                    }
                    for i in 0..FRAME {
                        // SAFETY: as above.
                        unsafe {
                            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, count.pipeline);
                            d.cmd_push_constants(
                                cb,
                                count.layout,
                                vk::ShaderStageFlags::ALL,
                                0,
                                &(to.address + 32768).to_le_bytes(),
                            );
                            d.cmd_dispatch(cb, side, side, 1);
                        }
                        step(cb, i);
                    }
                    barrier(d, cb, pre);
                    // SAFETY: as above.
                    unsafe { d.cmd_write_timestamp2(cb, S::ALL_COMMANDS, pool, 1) };
                })
                .unwrap();
                let mut t = [0u64; 2];
                // SAFETY: both were written, and the card is done.
                unsafe { d.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64) }
                    .unwrap();
                *best = best.min((t[1] - t[0]) as f64 * period / 1e6);
            }
        }
        for ((what, _), ms) in steps.iter().zip(&best) {
            eprintln!(
                "{:>4} groups, {what}: {ms:.4} ms a frame, {:.2} us a step over the title's barrier",
                side * side,
                (ms - best[0]) * 1e3 / f64::from(FRAME)
            );
        }
    }
    // SAFETY: idle.
    unsafe { d.destroy_query_pool(pool, None) };
    drop(steps);
    dev.free(&to);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// Prints what a frame's writes cost as the recorder records them, by
/// [`value_order`]; asserts that both ways give the same values, not a time.
#[test]
fn vk_gpu_serial_value_write_recorder_card_time() {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let d = &dev.device;
    let w = world(dev, "value-write-recorder");
    let count = counter_pipeline(&w);
    let cnt = args_buffer(dev);
    let vals = args_buffer(dev);
    let ci = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(2);
    // SAFETY: a valid create info; destroyed below.
    let pool = unsafe { d.create_query_pool(&ci, None) }.unwrap();
    let period = f64::from(dev.props.limits.timestamp_period);
    let uav = [ConsoleBarrier::Uav {
        image: None,
        buffer: None,
    }];
    let target = {
        use crate::sync::{barrier_access as BA, barrier_sync as BS};
        [ConsoleBarrier::Global {
            sync_before: BS::RENDER_TARGET,
            sync_after: BS::PIXEL_SHADING,
            access_before: BA::RENDER_TARGET,
            access_after: BA::SHADER_RESOURCE,
        }]
    };
    let mark = |r: &Recorder, i| {
        // SAFETY: recording outside a pass; the slots were reset.
        unsafe { d.cmd_write_timestamp2(r.cb(), S::ALL_COMMANDS, pool, i) };
    };
    // One list: its card time in ms.
    let list = |draws: bool, writes: bool, frame: u32| {
        // SAFETY: recording.
        dev.once(|cb| unsafe { d.cmd_reset_query_pool(cb, pool, 0, 2) })
            .unwrap();
        let mut r = w.recorder(dev);
        mark(&r, 0);
        setup(&mut r, &w, 0);
        r.set_pipeline(&count);
        r.set_root_view(Bind::Compute, Stage::Compute, 0, cnt.address);
        for i in 0..FRAME {
            if draws {
                r.draw(3, 1, 0, 0);
            } else {
                r.dispatch(8, 8, 1);
            }
            if writes {
                let at = u64::from(i) * 8;
                let value = u64::from(frame + i) | 7 << 32;
                r.write_value_buf(
                    vw(0x7000 + at, vals.address + at, value, true),
                    vals.buffer,
                    at,
                );
            }
            r.barrier_scoped(if draws { &target } else { &uav }, draws);
        }
        // (Ends the pass, and has the last barrier recorded.)
        r.full_barrier();
        r.dispatch(1, 1, 1);
        mark(&r, 1);
        w.run(dev, r.finish().unwrap());
        let mut t = [0u64; 2];
        // SAFETY: both were written, and the card is done.
        unsafe { d.get_query_pool_results(pool, 0, &mut t, vk::QueryResultFlags::TYPE_64) }
            .unwrap();
        if writes {
            for i in 0..FRAME {
                let at = i as usize * 2;
                assert_eq!(vals.words()[at..at + 2], [frame + i, 7]);
            }
        }
        (t[1] - t[0]) as f64 * period / 1e6
    };
    for draws in [false, true] {
        let mut took = [const { Vec::new() }; 3];
        for round in 0..40 {
            for (how, took) in took.iter_mut().enumerate() {
                value_order::SET.store([1, 1, 2][how], Relaxed);
                took.push(list(draws, how != 0, round * 3 + how as u32));
            }
        }
        value_order::SET.store(0, Relaxed);
        let mid = took.map(|mut t| {
            t.sort_unstable_by(f64::total_cmp);
            t[t.len() / 2]
        });
        eprintln!(
            "{}: no writes {:.4} ms a frame; {FRAME} writes, the title's barrier ahead {:.4} \
             (+{:.4}), behind {:.4} (+{:.4})",
            if draws { "draws" } else { "dispatches" },
            mid[0],
            mid[1],
            mid[1] - mid[0],
            mid[2],
            mid[2] - mid[0],
        );
    }
    // SAFETY: idle.
    unsafe { d.destroy_query_pool(pool, None) };
    dev.free(&cnt);
    dev.free(&vals);
    w.end(dev);
    k.vvl_check().unwrap();
}
