//! What a draw and a dispatch cost to record: the whole of it with the
//! driver, and the recorder's own part with a driver that does nothing.

use std::ffi::{CStr, c_void};
use std::time::{Duration, Instant};

use super::*;

/// Calls a list records, and the state changes among them (as a title's: a
/// root view and a push word a call, now and then a pipeline or a buffer).
const CALLS: u64 = 3000;

/// A command that does nothing (Win64 and System V callers clean up).
unsafe extern "system" fn nothing() {}

/// `d` with every function a no-op: only for the commands a recorder records.
fn deaf(d: &ash::Device) -> ash::Device {
    let load = |_: &CStr| nothing as *const () as *const c_void;
    // SAFETY: the bench calls only `vkCmd*` through it, which return nothing.
    unsafe { ash::Device::load_with(load, d.handle()) }
}

/// The ns a call takes on each of `threads` threads, over `ms`.
fn per_call(
    (w, dev): (&World, &Device),
    threads: usize,
    ms: u64,
    (mute, lean): (bool, bool),
    call: &(dyn Fn(&mut Recorder, u64) + Sync),
) -> f64 {
    let until = Instant::now() + Duration::from_millis(ms);
    let one = || {
        let mut best = f64::MAX;
        while Instant::now() < until {
            let mut r = w.recorder(dev);
            r.lean = lean;
            let real = mute.then(|| std::mem::replace(&mut r.dev, deaf(&dev.device)));
            let t = Instant::now();
            for i in 0..CALLS {
                call(&mut r, i);
                // (The tests' logs grow, which no list of the title's does.)
                r.fence_log.clear();
                r.exact_log.clear();
            }
            best = best.min(t.elapsed().as_nanos() as f64 / CALLS as f64);
            if let Some(d) = real {
                // The pass that the driver never heard of.
                r.pass_open = false;
                r.dev = d;
            }
            // (Dropped: never submitted.)
        }
        best
    };
    std::thread::scope(|s| {
        let all: Vec<_> = (0..threads).map(|_| s.spawn(one)).collect();
        all.into_iter().map(|t| t.join().unwrap()).sum::<f64>() / threads as f64
    })
}

/// Prints what a draw and a dispatch cost; asserts nothing about time.
#[test]
fn vk_gpu_p99_bench_draw_and_dispatch() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let w = world(dev, "rec-cost");
    let count = counter_pipeline(&w);
    let tri = w.tri;
    let buf = dev
        .buffer(
            1 << 20,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .unwrap();
    let b = buf.buffer;
    let begin = |r: &mut Recorder| {
        setup(r, &w, 0);
        let views: Vec<_> = (0..4).map(|s| (b, s * 65536, 65536, 16)).collect();
        r.set_vertex_buffers(0, &views);
        r.set_index_buffer(b, 0, 65536, vk::IndexType::UINT16);
    };
    let uav = ConsoleBarrier::Uav {
        image: None,
        buffer: None,
    };
    type Call<'a> = Box<dyn Fn(&mut Recorder, u64) + Sync + 'a>;
    let calls: Vec<(&str, Call<'_>)> = vec![
        (
            "draw, nothing changed",
            Box::new(|r, i| {
                if i == 0 {
                    begin(r);
                }
                r.draw_indexed(3, 1, 0, 0, 0);
            }),
        ),
        (
            "draw, a push word",
            Box::new(|r, i| {
                if i == 0 {
                    begin(r);
                }
                r.set_pipeline(&tri);
                r.set_user_data(Bind::Graphics, Stage::Pixel, 0, &[i as u32]);
                r.draw_indexed(3, 1, 0, 0, 0);
            }),
        ),
        (
            "draw, a push word, index and one of 4 vertex buffers",
            Box::new(|r, i| {
                if i == 0 {
                    begin(r);
                }
                r.set_pipeline(&tri);
                r.set_user_data(Bind::Graphics, Stage::Pixel, 0, &[i as u32]);
                r.set_index_buffer(b, i % 64 * 2, 4096, vk::IndexType::UINT16);
                r.set_vertex_buffers(1, &[(b, i % 64 * 16, 4096, 16)]);
                r.draw_indexed(3, 1, 0, 0, 0);
            }),
        ),
        (
            "dispatch, a root view",
            Box::new(|r, i| {
                r.set_pipeline(&count);
                r.set_root_view(Bind::Compute, Stage::Compute, 0, 0x1000 + i * 256);
                r.dispatch(1, 1, 1);
            }),
        ),
        (
            "dispatch, a root view and a barrier",
            Box::new(|r, i| {
                r.set_pipeline(&count);
                r.set_root_view(Bind::Compute, Stage::Compute, 0, 0x1000 + i * 256);
                r.barrier_scoped(&[uav], false);
                r.dispatch(1, 1, 1);
            }),
        ),
    ];
    for (what, call) in &calls {
        let mut out = format!("{what}:");
        for threads in [1, 4] {
            // In turns, the best of each.
            let mut best = [f64::MAX; 4];
            for _ in 0..4 {
                for (i, b) in best.iter_mut().enumerate() {
                    let how = (i & 1 != 0, i & 2 != 0);
                    *b = b.min(per_call((&w, dev), threads, 80, how, call));
                }
            }
            let [all, ours, lean, lean_ours] = best;
            out += &format!(
                " on {threads}: {all:.0} -> {lean:.0} ns (ours {ours:.0} -> {lean_ours:.0});"
            );
        }
        eprintln!("{out}");
    }
    dev.free(&buf);
    drop(calls);
    w.end(dev);
}

/// Prints what a recording's begin and end cost with a call in it, by itself and
/// for six threads at once; asserts nothing about time.
#[test]
fn vk_gpu_p99_bench_begin_and_end() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let w = world(dev, "begin-cost");
    let count = counter_pipeline(&w);
    eprintln!("a recorder: {} bytes", size_of::<Recorder>());
    for threads in [1, 6] {
        let one = || {
            let (mut begin, mut end) = (Vec::new(), Vec::new());
            for i in 0..600 {
                let t = Instant::now();
                let mut r = w.recorder(dev);
                begin.push(t.elapsed().as_nanos() as f64);
                r.set_pipeline(&count);
                r.set_root_view(Bind::Compute, Stage::Compute, 0, 0x1000 + i * 256);
                let t = Instant::now();
                drop(r);
                end.push(t.elapsed().as_nanos() as f64);
                std::thread::sleep(Duration::from_micros(200));
            }
            [begin, end].map(|mut v| {
                v.sort_unstable_by(f64::total_cmp);
                v[v.len() / 2]
            })
        };
        let all: Vec<[f64; 2]> = std::thread::scope(|s| {
            let all: Vec<_> = (0..threads).map(|_| s.spawn(one)).collect();
            all.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let mean = |i: usize| all.iter().map(|t| t[i]).sum::<f64>() / threads as f64;
        let (begin, end) = (mean(0), mean(1));
        eprintln!("on {threads}: begin {begin:.0} ns, end {end:.0} ns (medians)");
    }
    w.end(dev);
}

/// What the driver takes for each command a draw or dispatch may need.
/// Prints; asserts nothing about time.
#[test]
fn vk_gpu_p99_bench_driver_commands() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let w = world(dev, "driver-cost");
    let count = counter_pipeline(&w);
    let buf = dev
        .buffer(
            1 << 20,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .unwrap();
    let (d, b) = (&dev.device, buf.buffer);
    let bind = |cb, i: u64, n: usize| {
        let at: [u64; 4] = std::array::from_fn(|s| s as u64 * 65536 + i % 64 * 16);
        // SAFETY: recording; ranges inside the buffer.
        unsafe {
            d.cmd_bind_vertex_buffers2(
                cb,
                0,
                &[b; 4][..n],
                &at[..n],
                Some(&[4096; 4][..n]),
                Some(&[16; 4][..n]),
            )
        }
    };
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
    type Cmd<'a> = Box<dyn Fn(vk::CommandBuffer, u64) + 'a>;
    // SAFETY (all): recording with the state `setup` and one call emitted.
    let gfx: Vec<(&str, Cmd<'_>)> = vec![
        (
            "draw",
            Box::new(|cb, _| unsafe { d.cmd_draw_indexed(cb, 3, 1, 0, 0, 0) }),
        ),
        (
            "push 4 bytes",
            Box::new(|cb, i| unsafe {
                d.cmd_push_constants(
                    cb,
                    w.tri.layout,
                    vk::ShaderStageFlags::ALL,
                    16,
                    &(i as u32).to_le_bytes(),
                );
            }),
        ),
        (
            "push 32 bytes",
            Box::new(|cb, i| unsafe {
                d.cmd_push_constants(
                    cb,
                    w.tri.layout,
                    vk::ShaderStageFlags::ALL,
                    0,
                    &[i as u8; 32],
                );
            }),
        ),
        (
            "index buffer",
            Box::new(|cb, i| unsafe {
                d.cmd_bind_index_buffer(cb, b, i % 64 * 2, vk::IndexType::UINT16);
            }),
        ),
        ("1 vertex buffer", Box::new(|cb, i| bind(cb, i, 1))),
        ("4 vertex buffers", Box::new(|cb, i| bind(cb, i, 4))),
        (
            "graphics pipeline",
            Box::new(|cb, _| unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, w.tri.pipeline);
            }),
        ),
        (
            "topology",
            Box::new(|cb, i| unsafe {
                d.cmd_set_primitive_topology(
                    cb,
                    if i & 1 == 0 {
                        vk::PrimitiveTopology::TRIANGLE_LIST
                    } else {
                        vk::PrimitiveTopology::TRIANGLE_STRIP
                    },
                );
            }),
        ),
    ];
    let compute: Vec<(&str, Cmd<'_>)> = vec![
        (
            "dispatch",
            Box::new(|cb, _| unsafe { d.cmd_dispatch(cb, 1, 1, 1) }),
        ),
        (
            "compute pipeline",
            Box::new(|cb, _| unsafe {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, count.pipeline);
            }),
        ),
        (
            "compute barrier",
            Box::new(|cb, _| unsafe {
                d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb));
            }),
        ),
    ];
    let say = |set: &[(&str, Cmd<'_>)], pass: bool| {
        for (what, cmd) in set {
            // Alone, and with a draw or dispatch behind each.
            let [alone, with] = [false, true].map(|behind| {
                let mut best = f64::MAX;
                for _ in 0..30 {
                    let mut r = w.recorder(dev);
                    if pass {
                        setup(&mut r, &w, 0);
                        r.set_index_buffer(b, 0, 65536, vk::IndexType::UINT16);
                        r.draw_indexed(3, 1, 0, 0, 0);
                    } else {
                        r.set_pipeline(&count);
                        r.dispatch(1, 1, 1);
                    }
                    let cb = r.cb();
                    let t = Instant::now();
                    for i in 0..CALLS {
                        cmd(cb, i);
                        if behind {
                            set[0].1(cb, i);
                        }
                    }
                    best = best.min(t.elapsed().as_nanos() as f64 / CALLS as f64);
                }
                best
            });
            eprintln!("{what}: {alone:.0} ns, with a call behind it {with:.0} ns");
        }
    };
    say(&gfx, true);
    say(&compute, false);
    drop((gfx, compute));
    dev.free(&buf);
    w.end(dev);
}

/// What a command pool's reset takes, and the recording after it, with its
/// memory kept and given back. Prints; asserts nothing about time.
#[test]
fn vk_gpu_p99_bench_arena_resets() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let d = &dev.device;
    let w = world(dev, "reset-cost");
    let count = counter_pipeline(&w);
    for (calls, bufs) in [(500u64, 1), (4000, 1), (4000, 6), (12000, 1), (12000, 6)] {
        let mut out = format!("{calls} dispatches in {bufs} buffers:");
        for flags in [
            vk::CommandPoolResetFlags::empty(),
            vk::CommandPoolResetFlags::RELEASE_RESOURCES,
        ] {
            let ci = vk::CommandPoolCreateInfo::default()
                .flags(vk::CommandPoolCreateFlags::TRANSIENT)
                .queue_family_index(dev.family);
            let (mut reset, mut rec) = (Vec::new(), Vec::new());
            // SAFETY: a pool of ours, whose buffers are never submitted.
            unsafe {
                let pool = d.create_command_pool(&ci, None).unwrap();
                let ai = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(bufs);
                let cbs = d.allocate_command_buffers(&ai).unwrap();
                for _ in 0..12 {
                    let t = Instant::now();
                    for &cb in &cbs {
                        begin_cb(d, cb).unwrap();
                        w.heap
                            .bind(dev, &w.samplers, cb, count.layout, count.bind_point);
                        d.cmd_bind_pipeline(cb, count.bind_point, count.pipeline);
                        for i in 0..calls / u64::from(bufs) {
                            let at = (0x1000 + i * 256).to_le_bytes();
                            let all = vk::ShaderStageFlags::ALL;
                            d.cmd_push_constants(cb, count.layout, all, 0, &at);
                            d.cmd_dispatch(cb, 1, 1, 1);
                        }
                        d.end_command_buffer(cb).unwrap();
                    }
                    rec.push(t.elapsed().as_nanos() as f64 / 1e3);
                    let t = Instant::now();
                    d.reset_command_pool(pool, flags).unwrap();
                    reset.push(t.elapsed().as_nanos() as f64 / 1e3);
                }
                d.destroy_command_pool(pool, None);
            }
            for v in [&mut reset, &mut rec] {
                v.sort_unstable_by(f64::total_cmp);
            }
            out += &format!(
                " {flags:?} reset {:.0} us, recording {:.0} us;",
                reset[6], rec[6]
            );
        }
        eprintln!("{out}");
    }
    w.end(dev);
}

/// Eight short lists' resets: a pool for each, as the arenas are, against one pool
/// for all eight, and a reset of each buffer alone. Prints; asserts nothing about
/// time.
#[test]
fn vk_gpu_p99_bench_resets_of_shared_pools() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let d = &dev.device;
    let w = world(dev, "reset-shared");
    let count = counter_pipeline(&w);
    let make = |flags, bufs| {
        let ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT | flags)
            .queue_family_index(dev.family);
        // SAFETY: valid create infos; destroyed below.
        unsafe {
            let pool = d.create_command_pool(&ci, None).unwrap();
            let ai = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(bufs);
            (pool, d.allocate_command_buffers(&ai).unwrap())
        }
    };
    let alone = vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER;
    let none = vk::CommandPoolCreateFlags::empty();
    let ways = [
        ("a pool each", (0..8).map(|_| make(none, 1)).collect()),
        ("one pool", vec![make(none, 8)]),
        ("one pool, buffers reset alone", vec![make(alone, 8)]),
    ];
    for calls in [20u64, 200, 1500] {
        let mut out = format!("8 lists of {calls} calls:");
        for (what, pools) in &ways {
            let mut took = Vec::new();
            for _ in 0..200 {
                // SAFETY: pools of ours, whose buffers are never submitted.
                unsafe {
                    for &cb in pools.iter().flat_map(|(_, cbs)| cbs) {
                        begin_cb(d, cb).unwrap();
                        w.heap
                            .bind(dev, &w.samplers, cb, count.layout, count.bind_point);
                        d.cmd_bind_pipeline(cb, count.bind_point, count.pipeline);
                        for i in 0..calls {
                            let at = (0x1000 + i * 256).to_le_bytes();
                            let all = vk::ShaderStageFlags::ALL;
                            d.cmd_push_constants(cb, count.layout, all, 0, &at);
                            d.cmd_dispatch(cb, 1, 1, 1);
                        }
                        d.end_command_buffer(cb).unwrap();
                    }
                    let t = Instant::now();
                    for (pool, cbs) in pools {
                        if what.ends_with("alone") {
                            for &cb in cbs {
                                d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                                    .unwrap();
                            }
                        } else {
                            d.reset_command_pool(*pool, vk::CommandPoolResetFlags::empty())
                                .unwrap();
                        }
                    }
                    took.push(t.elapsed().as_nanos() as f64 / 1e3);
                }
            }
            took.sort_unstable_by(f64::total_cmp);
            out += &format!(" {what} {:.2} us;", took[took.len() / 4]);
        }
        eprintln!("{out}");
    }
    for (pool, _) in ways.into_iter().flat_map(|(_, pools)| pools) {
        // SAFETY: made above, never submitted.
        unsafe { d.destroy_command_pool(pool, None) };
    }
    w.end(dev);
}

/// The memory of the process that a recorded call takes and keeps, after a plain reset and after one that gives it back: what
/// `w22a::Budget`'s number is from. Prints; asserts nothing.
#[test]
fn vk_gpu_p99_bench_arena_memory() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let d = &dev.device;
    let w = world(dev, "reset-mem");
    let count = counter_pipeline(&w);
    // (The driver keeps it in the process: `VK_EXT_memory_budget` shows none.)
    let used = || -> i64 {
        let m = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
        let pages = m.split(' ').nth(1).and_then(|v| v.parse().ok());
        pages.unwrap_or(0i64) * 4096
    };
    // (One size a process: the driver keeps for the next what one gave back.)
    let size = std::env::var("VICTORY_TEST_CALLS").ok();
    for calls in [size.and_then(|v| v.parse().ok()).unwrap_or(1000u64)] {
        let pools = (400_000 / calls).min(200);
        let before = used();
        let ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(dev.family);
        // SAFETY: pools of ours, whose buffers are never submitted.
        unsafe {
            let all: Vec<_> = (0..pools)
                .map(|_| {
                    let pool = d.create_command_pool(&ci, None).unwrap();
                    let ai = vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1);
                    let cb = d.allocate_command_buffers(&ai).unwrap()[0];
                    begin_cb(d, cb).unwrap();
                    w.heap
                        .bind(dev, &w.samplers, cb, count.layout, count.bind_point);
                    d.cmd_bind_pipeline(cb, count.bind_point, count.pipeline);
                    for i in 0..calls {
                        let at = (0x1000 + i * 256).to_le_bytes();
                        let all = vk::ShaderStageFlags::ALL;
                        d.cmd_push_constants(cb, count.layout, all, 0, &at);
                        d.cmd_dispatch(cb, 1, 1, 1);
                    }
                    d.end_command_buffer(cb).unwrap();
                    pool
                })
                .collect();
            let n = (pools * calls) as i64;
            let per = |now: i64| (now - before) / n;
            let full = per(used());
            for &p in &all {
                d.reset_command_pool(p, vk::CommandPoolResetFlags::empty())
                    .unwrap();
            }
            let plain = per(used());
            for &p in &all {
                d.reset_command_pool(p, vk::CommandPoolResetFlags::RELEASE_RESOURCES)
                    .unwrap();
            }
            let given = per(used());
            for p in all {
                d.destroy_command_pool(p, None);
            }
            eprintln!(
                "{pools} pools of {calls} calls, bytes a call: recorded {full:?}, plain reset {plain:?}, released {given:?}"
            );
        }
    }
    w.end(dev);
}

/// The resets of ten pools, reused 128 times each for the same recordings (six
/// of 300 calls, then 2,000, 2,000, 5,000 and 12,000 in six buffers), by the
/// rule of before and by the one with 64 reuses (`w22a::Kept`). Prints; asserts
/// how many give their memory back.
#[test]
fn vk_gpu_p99_bench_arena_rules() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let d = &dev.device;
    let w = world(dev, "reset-rules");
    let count = counter_pipeline(&w);
    const SIZES: [(u32, u32); 10] = [
        (300, 1),
        (300, 1),
        (300, 1),
        (300, 1),
        (300, 1),
        (300, 1),
        (2000, 1),
        (2000, 1),
        (5000, 1),
        (12_000, 6),
    ];
    let ci = vk::CommandPoolCreateInfo::default()
        .flags(vk::CommandPoolCreateFlags::TRANSIENT)
        .queue_family_index(dev.family);
    let mut released = Vec::new();
    for every in [0, 64] {
        let kept = w22a::Kept::default();
        let (mut ns, mut n) = ([0u64; 2], [0u32; 2]);
        // SAFETY: pools of ours, whose buffers are never submitted.
        unsafe {
            let mut pools: Vec<_> = SIZES
                .iter()
                .map(|&(_, bufs)| {
                    let pool = d.create_command_pool(&ci, None).unwrap();
                    let ai = vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(bufs);
                    (pool, d.allocate_command_buffers(&ai).unwrap(), 0)
                })
                .collect();
            for reuse in 1..=128 {
                for ((pool, cbs, mine), (calls, bufs)) in pools.iter_mut().zip(SIZES) {
                    for &cb in cbs.iter() {
                        begin_cb(d, cb).unwrap();
                        w.heap
                            .bind(dev, &w.samplers, cb, count.layout, count.bind_point);
                        d.cmd_bind_pipeline(cb, count.bind_point, count.pipeline);
                        for i in 0..calls / bufs {
                            let at = (0x1000 + u64::from(i) * 256).to_le_bytes();
                            let all = vk::ShaderStageFlags::ALL;
                            d.cmd_push_constants(cb, count.layout, all, 0, &at);
                            d.cmd_dispatch(cb, 1, 1, 1);
                        }
                        d.end_command_buffer(cb).unwrap();
                    }
                    let keep = kept.keep(every, reuse, bufs as usize, calls, mine);
                    let flags = match keep {
                        true => vk::CommandPoolResetFlags::empty(),
                        false => vk::CommandPoolResetFlags::RELEASE_RESOURCES,
                    };
                    let t = Instant::now();
                    d.reset_command_pool(*pool, flags).unwrap();
                    ns[usize::from(!keep)] += t.elapsed().as_nanos() as u64;
                    n[usize::from(!keep)] += 1;
                }
            }
            for (pool, _, _) in pools {
                d.destroy_command_pool(pool, None);
            }
        }
        eprintln!(
            "every={every}: {} plain resets {} us, {} releases {} us: {:.1} us a reset",
            n[0],
            ns[0] / 1000,
            n[1],
            ns[1] / 1000,
            (ns[0] + ns[1]) as f64 / 1e3 / f64::from(n[0] + n[1])
        );
        released.push(n[1]);
    }
    assert_eq!(released, [8 * 16 + 2 * 128, 10 * 2]);
    w.end(dev);
}

/// `n` graphics pipelines of the triangle's shaders, each with other fixed state.
fn many(w: &World, n: u32) -> Vec<Pipeline> {
    let spirv = |w: &[u32]| {
        Arc::new(Spirv {
            words: w.to_vec(),
            wave_size: 0,
        })
    };
    let root = |user, base| RootLayout {
        user_data_words: user,
        push_base: base,
        ..Default::default()
    };
    let (v, f) = (spirv(TRI_VERT), spirv(TRI_FRAG));
    let tickets: Vec<_> = (0..n)
        .map(|i| {
            let mut k = key();
            // (The bias is off without a depth target, and part of the state.)
            k.raster.depth_bias = Some((i, 0, 0));
            k.raster.cull = vk::CullModeFlags::from_raw(i % 3);
            k.raster.front_ccw = i % 2 == 0;
            k.blend[0].enable = i % 5 == 0;
            let stages = vec![
                (Stage::Vertex, v.clone(), root(2, 0)),
                (Stage::Pixel, f.clone(), root(4, 16)),
            ];
            w.pool.graphics(&k, stages)
        })
        .collect();
    tickets
        .into_iter()
        .map(|t| w.pool.wait(t).unwrap())
        .collect()
}

/// What `vkCmdBindPipeline` and a draw behind it take by how many pipelines are
/// bound in turn, with the caches as a title leaves them (`cold`: 1 MB is read
/// between two draws' worth of 64), and with the pipeline's first lines fetched
/// a draw ahead. Prints; asserts nothing about time.
#[test]
fn vk_gpu_p99_bench_binds_of_many_pipelines() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let w = world(dev, "many-pipelines");
    let all = many(&w, 1024);
    let ptrs = all.iter().filter(|p| {
        use ash::vk::Handle;
        p.pipeline.as_raw() > 1 << 32
    });
    eprintln!(
        "{} of {} handles look like addresses",
        ptrs.count(),
        all.len()
    );
    let d = &dev.device;
    let other = vec![1u64; 4 << 20 >> 3];
    let at = |i: u64, n: usize| ((i.wrapping_mul(0x9E37_79B1) >> 7) % n as u64) as usize;
    for n in [1usize, 2, 48, 192, 1024] {
        let mut out = format!("{n} pipelines:");
        for (cold, lines) in [(false, 0), (true, 0), (true, 4), (true, 16), (true, 64)] {
            let mut took: Vec<f64> = Vec::new();
            for _ in 0..12 {
                let mut r = w.recorder(dev);
                setup(&mut r, &w, 0);
                r.set_index_buffer(vk::Buffer::null(), 0, 0, vk::IndexType::UINT16);
                r.draw(3, 1, 0, 0);
                let cb = r.cb();
                let mut sum = 0;
                for run in 0..CALLS / 64 {
                    if cold {
                        sum += other.iter().step_by(8).sum::<u64>();
                    }
                    let t = Instant::now();
                    for i in run * 64..(run + 1) * 64 {
                        // SAFETY: recording in a pass; a prefetch never faults.
                        unsafe {
                            if lines != 0 {
                                use ash::vk::Handle;
                                use std::arch::x86_64::*;
                                let p = all[at(i + 1, n)].pipeline.as_raw() as *const i8;
                                for l in 0..lines {
                                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(l * 64));
                                }
                            }
                            let p = all[at(i, n)].pipeline;
                            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p);
                            d.cmd_draw(cb, 3, 1, 0, 0);
                        }
                    }
                    took.push(t.elapsed().as_nanos() as f64 / 64.0);
                }
                std::hint::black_box(sum);
            }
            took.sort_unstable_by(f64::total_cmp);
            let what = if cold { "cold" } else { "warm" };
            out += &format!(" {what}, {lines} lines {:.0} ns;", took[took.len() / 4]);
        }
        eprintln!("{out}");
    }
    w.end(dev);
}

/// What pushes of each length take alone, and with a draw or a dispatch behind
/// them. Prints; asserts nothing about time.
#[test]
fn vk_gpu_p99_bench_push_lengths() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let w = world(dev, "push-lengths");
    let count = counter_pipeline(&w);
    let d = &dev.device;
    for compute in [false, true] {
        let mut out = String::from(if compute { "dispatch:" } else { "draw:" });
        for len in [0usize, 4, 16, 64, 128, 256] {
            let mut best = f64::MAX;
            for _ in 0..20 {
                let mut r = w.recorder(dev);
                if compute {
                    r.set_pipeline(&count);
                    r.dispatch(1, 1, 1);
                } else {
                    setup(&mut r, &w, 0);
                    r.draw(3, 1, 0, 0);
                }
                let cb = r.cb();
                let t = Instant::now();
                for i in 0..CALLS {
                    // SAFETY: recording with the state of the call above.
                    unsafe {
                        if len != 0 {
                            let all = vk::ShaderStageFlags::ALL;
                            let bytes = [i as u8; 256];
                            d.cmd_push_constants(cb, w.tri.layout, all, 0, &bytes[..len]);
                        }
                        if compute {
                            d.cmd_dispatch(cb, 1, 1, 1);
                        } else {
                            d.cmd_draw(cb, 3, 1, 0, 0);
                        }
                    }
                }
                best = best.min(t.elapsed().as_nanos() as f64 / CALLS as f64);
            }
            out += &format!(" {len} bytes {best:.0} ns;");
        }
        eprintln!("{out}");
    }
    w.end(dev);
}

/// What a barrier between two dispatches takes by its scopes. Prints; asserts
/// nothing about time.
#[test]
fn vk_gpu_p99_bench_barrier_scopes() {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let w = world(dev, "barrier-scopes");
    let count = counter_pipeline(&w);
    let d = &dev.device;
    let (cs, xf) = (S::COMPUTE_SHADER, S::ALL_TRANSFER);
    let all = S::ALL_COMMANDS;
    let non = NON_GFX_STAGES;
    let ind = S::DRAW_INDIRECT;
    let (sw, sr) = (A::SHADER_WRITE, A::SHADER_READ);
    let rw = sw | sr;
    let mw = A::MEMORY_WRITE;
    let mrw = A::MEMORY_READ | mw;
    let ir = A::INDIRECT_COMMAND_READ;
    let n = A::NONE;
    let cases: Vec<(&str, Vec<Dep>)> = vec![
        ("none", vec![]),
        ("cs>cs exec", vec![(cs, n, cs, n)]),
        ("cs w>cs r", vec![(cs, sw, cs, sr)]),
        ("cs w>cs rw", vec![(cs, sw, cs, rw)]),
        ("cs w>cs r+ind", vec![(cs, sw, cs | ind, rw | ir)]),
        ("cs w>all rw", vec![(cs, sw, all, rw)]),
        ("cs w>all mrw", vec![(cs, sw, all, mrw)]),
        (
            "non w>all mrw",
            vec![(non, sw | A::TRANSFER_WRITE, all, mrw)],
        ),
        ("non w>cs rw", vec![(non, sw | A::TRANSFER_WRITE, cs, rw)]),
        ("all mw>all mrw", vec![(all, mw, all, mrw)]),
        ("all mw>cs r", vec![(all, mw, cs, sr)]),
        ("xf w>cs r", vec![(xf, A::TRANSFER_WRITE, cs, sr)]),
        (
            "cs>cs st",
            vec![(cs, A::SHADER_STORAGE_WRITE, cs, A::SHADER_STORAGE_READ)],
        ),
        ("two cs w>cs r", vec![(cs, sw, cs, sr); 2]),
    ];
    for (what, deps) in &cases {
        let mut best = [f64::MAX; 2];
        for (with, best) in best.iter_mut().enumerate() {
            for _ in 0..20 {
                let mut r = w.recorder(dev);
                r.set_pipeline(&count);
                r.dispatch(1, 1, 1);
                let cb = r.cb();
                let t = Instant::now();
                for _ in 0..CALLS {
                    for &(ss, sa, ds, da) in deps {
                        let mb = [vk::MemoryBarrier2::default()
                            .src_stage_mask(ss)
                            .src_access_mask(sa)
                            .dst_stage_mask(ds)
                            .dst_access_mask(da)];
                        let di = vk::DependencyInfo::default().memory_barriers(&mb);
                        // SAFETY: recording outside a pass.
                        unsafe { d.cmd_pipeline_barrier2(cb, &di) };
                    }
                    if with != 0 {
                        // SAFETY: as above, with the state of the dispatch.
                        unsafe { d.cmd_dispatch(cb, 1, 1, 1) };
                    }
                }
                *best = best.min(t.elapsed().as_nanos() as f64 / CALLS as f64);
            }
        }
        eprintln!(
            "{what}: alone {:.0} ns, with a dispatch {:.0} ns",
            best[0], best[1]
        );
    }
    w.end(dev);
}

/// What changing between two graphics pipelines takes by what they differ in.
/// Prints; asserts nothing about time.
#[test]
fn vk_gpu_p99_bench_binds_by_difference() {
    let Some(k) = crate::testkit::Kit::for_test() else {
        return;
    };
    let dev = &k.dev;
    let w = world(dev, "bind-differs");
    let d = &dev.device;
    let spirv = |w: &[u32]| {
        Arc::new(Spirv {
            words: w.to_vec(),
            wave_size: 0,
        })
    };
    let root = |user, base| RootLayout {
        user_data_words: user,
        push_base: base,
        ..Default::default()
    };
    let made = |change: &dyn Fn(&mut GraphicsKey)| {
        let mut k = key();
        change(&mut k);
        let stages = vec![
            (Stage::Vertex, spirv(TRI_VERT), root(2, 0)),
            (Stage::Pixel, spirv(TRI_FRAG), root(4, 16)),
        ];
        w.pool.wait(w.pool.graphics(&k, stages)).unwrap()
    };
    type Change = Box<dyn Fn(&mut GraphicsKey)>;
    let cases: Vec<(&str, Change)> = vec![
        ("itself", Box::new(|_| {})),
        ("the program's name", Box::new(|k| k.stages[1].1 = [9; 32])),
        (
            "culling",
            Box::new(|k| k.raster.cull = vk::CullModeFlags::BACK),
        ),
        ("bias", Box::new(|k| k.raster.depth_bias = Some((1, 0, 0)))),
        ("blending", Box::new(|k| k.blend[0].enable = true)),
        (
            "depth test",
            Box::new(|k| k.depth_stencil.depth_test = true),
        ),
    ];
    for (what, change) in &cases {
        let two = [w.tri, made(change)];
        let mut best = f64::MAX;
        for _ in 0..30 {
            let mut r = w.recorder(dev);
            setup(&mut r, &w, 0);
            r.draw(3, 1, 0, 0);
            let cb = r.cb();
            let t = Instant::now();
            for i in 0..CALLS as usize {
                // SAFETY: recording in a pass.
                unsafe {
                    let p = two[i & 1].pipeline;
                    d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p);
                    d.cmd_draw(cb, 3, 1, 0, 0);
                }
            }
            best = best.min(t.elapsed().as_nanos() as f64 / CALLS as f64);
        }
        eprintln!("a bind and a draw, the other differs in {what}: {best:.0} ns");
    }
    w.end(dev);
}
