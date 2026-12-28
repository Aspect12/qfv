//! What a draw and a dispatch cost when the title has used the processor's caches
//! in between, with as many pipelines as a dense scene has: each has shaders of
//! its own, and a list uses most of them once or twice.

use super::gpu_critpath_bench::{far, lists, scene_pso};
use super::gpu_dense_bench::{buffer, buffer_view, execute_indirect, signature, table_uav};
use super::*;
use std::sync::Barrier;

const THREADS: [usize; 2] = [1, 6];
const PIPELINES: usize = 320;
/// Calls between two sweeps of the caches, and calls of a list.
const RUN: usize = 16;
const CALLS: usize = 480;
const LISTS: usize = 24;

/// What the title touches between two runs: more than a core's own caches hold.
const SWEEP: usize = 1 << 20;

/// The lower quartile, in ns, of what `call(thread, i)` takes over runs of
/// [`RUN`], the caches swept before each.
fn cost(threads: usize, call: &(dyn Fn(usize, usize) + Sync)) -> f64 {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    let start = &Barrier::new(threads);
    let mut took: Vec<f64> = std::thread::scope(|s| {
        let all: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    // SAFETY: the pseudo handle of the calling thread. (Below this
                    // priority each lock is two system calls.)
                    unsafe { SetThreadPriority(GetCurrentThread(), victory_mem::ceiling::FLOOR) };
                    let mut lines = vec![1u64; SWEEP / 8];
                    let mut took = Vec::new();
                    start.wait();
                    for list in 0..=LISTS {
                        for run in 0..CALLS / RUN {
                            lines.iter_mut().step_by(8).for_each(|x| *x += 1);
                            let from = Instant::now();
                            (run * RUN..(run + 1) * RUN).for_each(|i| call(t, i));
                            // The first run has the reset, the last the close.
                            if list != 0 && run != 0 && run + 1 != CALLS / RUN {
                                took.push(from.elapsed().as_nanos() as f64 / RUN as f64);
                            }
                        }
                    }
                    took
                })
            })
            .collect();
        all.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    took.sort_unstable_by(f64::total_cmp);
    took[took.len() / 4]
}

fn say(what: &str, call: &(dyn Fn(usize, usize) + Sync)) {
    let ns = THREADS.map(|n| format!("{:.0} ns on {n}", cost(n, call)));
    eprintln!("cold: {what}: {}", ns.join(", "));
}

/// Prints what a draw and an indirect one cost; asserts that none is skipped, and
/// nothing about time.
#[test]
fn gpu_vk_cold_bench_draws() {
    if !in_vk() {
        return;
    }
    backend();
    victory_vk::addr::epoch::enable();
    let heap = make_heap(4096, title() + 16 * MIB);
    let (tables, heap_of) = (heap.start, heap.this as usize);
    let mut rtv_memory = Vec::new();
    let rt = render_target(28);
    let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
    let (arguments, sign) = (
        buffer(title() + 8 * MIB) as usize,
        signature(1, 20) as usize,
    );
    let index = title() as u64;
    let before = counts();
    let psos: Vec<usize> = (0..PIPELINES).map(|n| scene_pso(n) as usize).collect();
    let all = lists(psos[0] as This);
    for indirect in [false, true] {
        let (psos, all) = (&psos, &all);
        let what = if indirect {
            "an indirect draw"
        } else {
            "a draw"
        };
        say(what, &move |t, i| {
            let (l, a) = (all[t].0 as This, all[t].1 as This);
            if i == 0 {
                assert_eq!(reset(l, a, psos[0] as This), S_OK);
                set_heaps(l, &[heap_of as This]);
                set_targets(l, &handle);
                set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
                set_scissor(l, [0, 0, 64, 64]);
                set_topology(l, 4);
            }
            let x = far(t, i);
            set_pipeline(l, psos[x % PIPELINES] as This);
            graphics_constants(l, 0, &[(i & 1) as u32]);
            graphics_constants(l, 5, &[i as u32; 2]);
            graphics_table(l, 6, tables + (x % 4096 * 32) as u64);
            graphics_table(l, 7, tables + (x / 7 % 4096 * 32) as u64);
            if indirect {
                let view = IndexView {
                    address: index + (x % 1024 * 256) as u64,
                    size: 4096,
                    format: 57,
                };
                slot::<extern "system" fn(This, *const IndexView)>(l, 0x178)(l, &view);
                let at = (i % 1024 * 20) as u64;
                execute_indirect(l, sign as This, arguments as This, at);
            } else {
                draw_plain(l, 3);
            }
            if i == CALLS - 1 {
                assert_eq!(close(l), S_OK);
            }
        });
    }
    let after = counts();
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    let made = 2 * 7 * (LISTS + 1) * CALLS;
    assert_eq!(after.draws - before.draws, made as u64);
    let own = [arguments, sign];
    for o in all
        .into_iter()
        .flat_map(|(l, a)| [l, a])
        .chain(psos)
        .chain(own)
    {
        assert_eq!(release(o as This), 0);
    }
    assert_eq!(release(rt), 0);
    vvl_clean();
}

/// Prints what a dispatch and an indirect one cost whose program writes a texture and
/// three buffers through a table; asserts that none is skipped, and nothing about
/// time.
#[test]
fn gpu_vk_cold_bench_dispatches() {
    if !in_vk() {
        return;
    }
    backend();
    victory_vk::addr::epoch::enable();
    const TABLES: u32 = 256;
    let base = title();
    for i in 0..64usize {
        crate::title_buffers::register(0xb000 + i, (base + i * 0x10000) as u64, 0x10000);
    }
    let heap = make_heap(TABLES * 4, base + 20 * MIB);
    let buffers = low_title() as u64;
    for t in 0..TABLES {
        for b in 0..3 {
            let at = buffers + u64::from(t * 3 + b) * 0x4000;
            create_raw_uav(heap.handle(t * 4 + b), at, 64);
        }
        let mut resource = [0u32; 14];
        (resource[0], resource[4], resource[6]) = (3, 64, 64);
        (resource[7], resource[8], resource[9]) = (1 | 1 << 16, 28, 1);
        resource[12] = 4;
        let at = base as u64 + 16 * MIB as u64 + u64::from(t % 32) * 0x1_0000;
        let mut view = [0u32; 16];
        (view[0], view[1]) = (28, 4);
        (view[10], view[11]) = (at as u32, (at >> 32) as u32);
        slot::<extern "system" fn(This, *const [u32; 14], *const [u32; 16], u64)>(dev(), 0x238)(
            dev(),
            &resource,
            &view,
            heap.handle(t * 4 + 3),
        );
    }
    let psos: Vec<usize> = (0..PIPELINES)
        .map(|n| {
            let name = format!("cold tables {n}").into_bytes();
            let mut t = translated(
                hex(CS_TABLE),
                vec![
                    user(0, 0, RootType::Constants, 0),
                    user(1, 0, RootType::Constants, 1),
                    user(2, 0, RootType::Constants, 2),
                    user(4, 1, RootType::Table, 0),
                ],
                vec![],
                vec![2],
            );
            t.used = (0..4).map(|i| table_uav(1, i * 8)).collect();
            prime_translation("compute", &name, t);
            compute_pso(&name) as usize
        })
        .collect();
    let (arguments, sign) = (buffer(base + 8 * MIB) as usize, signature(2, 12) as usize);
    let before = counts();
    let all = lists(psos[0] as This);
    let (heap_of, tables) = (heap.this as usize, heap.start);
    let kinds = [(false, false), (true, false), (true, true)];
    for (indirect, barrier) in kinds {
        let (psos, all) = (&psos, &all);
        let what = match (indirect, barrier) {
            (false, _) => "a dispatch",
            (true, false) => "an indirect dispatch",
            (true, true) => "an indirect dispatch and a barrier",
        };
        say(what, &move |t, i| {
            let (l, a) = (all[t].0 as This, all[t].1 as This);
            if i == 0 {
                assert_eq!(reset(l, a, psos[0] as This), S_OK);
                set_heaps(l, &[heap_of as This]);
            }
            let x = far(t, i);
            set_pipeline(l, psos[x % PIPELINES] as This);
            compute_uav(l, 2, (base + 2 * MIB + x / 7 % 4096 * 256) as u64);
            compute_constants(l, 0, &[i as u32, 100, 1000]);
            let table = (x / 3 % TABLES as usize) as u64;
            compute_table(l, 1, tables + table * 4 * 32);
            if indirect {
                let at = (i % 1024 * 12) as u64;
                execute_indirect(l, sign as This, arguments as This, at);
            } else {
                dispatch(l, 1, 1, 1);
            }
            if barrier {
                // An unordered access barrier of no resource, aligned as the title's.
                let one = [[2u64, 0, 0, 0]];
                slot::<extern "system" fn(This, u32, *const [u64; 4]) -> u32>(l, 0xd0)(
                    l,
                    1,
                    one.as_ptr(),
                );
            }
            if i == CALLS - 1 {
                assert_eq!(close(l), S_OK);
            }
        });
    }
    let after = counts();
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    let made = kinds.len() * 7 * (LISTS + 1) * CALLS;
    assert_eq!(after.dispatches - before.dispatches, made as u64);
    let own = [arguments, sign];
    for o in all
        .into_iter()
        .flat_map(|(l, a)| [l, a])
        .chain(psos)
        .chain(own)
    {
        assert_eq!(release(o as This), 0);
    }
    for i in 0..64usize {
        crate::title_buffers::unregister(0xb000 + i, (base + i * 0x10000) as u64);
    }
    vvl_clean();
}

/// Prints what making a view costs, each into a place of its own: one of a placed
/// buffer and the builder's of a block of constants into memory that no card sees, a
/// constant buffer's into the shader-visible heap. Asserts nothing about time.
#[test]
fn gpu_vk_cold_bench_views() {
    if !in_vk() {
        return;
    }
    backend();
    victory_vk::addr::epoch::enable();
    const SHAPES: usize = 3000;
    const PLACES: usize = 8192;
    let data = low_title() as u64;
    let heap = make_heap((PLACES * THREADS[1]) as u32, title());
    let slots = vec![[0u32; 8]; PLACES * THREADS[1]];
    let (own, seen) = (slots.as_ptr() as u64, heap.start);
    let at = |t: usize, i: usize| ((t * PLACES + far(t, i) % PLACES) * 32) as u64;
    let views: Vec<_> = (0..SHAPES)
        .map(|n| buffer_view(n, data + (n % 4096) as u64 * 256))
        .collect();
    let views = &views;
    say("a placed buffer's view", &move |t, i| {
        let (resource, view) = &views[far(t, i * 3) % SHAPES];
        crate::descriptor::create_placed_srv(std::ptr::null(), resource, view, own + at(t, i));
    });
    let fixed = &crate::descriptor::FixedSrv::new(0);
    say("a block of constants' view", &move |t, i| {
        let from = data + (far(t, i) % 65536 * 128) as u64;
        // SAFETY: a slot of `slots`.
        unsafe { fixed.make(own + at(t, i), from, 0x80) };
    });
    say("a constant buffer's view", &move |t, i| {
        let from = data + (far(t, i) % 4096 * 256) as u64;
        let desc = [from as u32, (from >> 32) as u32, 256, 0];
        crate::descriptor::create_cbv(std::ptr::null(), &desc, seen + at(t, i));
    });
    vvl_clean();
}
