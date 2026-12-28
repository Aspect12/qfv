//! What a draw's stage binds cost with as many shaders as a scene has: each
//! pipeline has its own two, and each draw sets roots that both read.

use super::*;
use std::sync::Barrier;

const THREADS: [usize; 2] = [1, 6];
const CALLS: usize = 1536;
/// Pipelines, each with shaders of its own.
const MOST: usize = 512;
const ROUNDS: usize = 30;

/// The lower quartile over rounds of what `call(thread, i)` takes, in ns, with
/// `threads` threads at it, `CALLS` a round.
fn cost(threads: usize, call: &(dyn Fn(usize, usize) + Sync)) -> f64 {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    const RUN: usize = 128;
    let start = &Barrier::new(threads);
    let mut took: Vec<f64> = std::thread::scope(|s| {
        let all: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    // SAFETY: the pseudo handle of the calling thread. (Below this
                    // priority each lock is two system calls.)
                    unsafe { SetThreadPriority(GetCurrentThread(), victory_mem::ceiling::FLOOR) };
                    let mut took = Vec::new();
                    for round in 0..=ROUNDS {
                        start.wait();
                        for run in 0..CALLS / RUN {
                            let from = Instant::now();
                            (run * RUN..(run + 1) * RUN).for_each(|i| call(t, i));
                            // The first run has the reset, the last the close.
                            if round != 0 && run != 0 && run + 1 != CALLS / RUN {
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

/// A pipeline of the triangle shaders whose words come from constants and
/// tables, as the title's do. (The programs read as many words as these.)
pub(super) fn scene_pso(n: usize) -> This {
    let (vs, ps) = (
        format!("critical path vertex {n}").into_bytes(),
        format!("critical path pixel {n}").into_bytes(),
    );
    let mut v = translated(
        hex(VS_TRI),
        vec![user(0, 0, RootType::Constants, 0)],
        vec![],
        vec![],
    );
    v.host.stage = HwStage::Vs;
    let data = vec![
        user(0, 5, RootType::Constants, 0),
        user(1, 5, RootType::Constants, 1),
        user(2, 6, RootType::Table, 0),
        user(3, 7, RootType::Table, 0),
    ];
    let mut p = translated(hex(PS_COLOR), data, vec![], vec![]);
    p.host.stage = HwStage::Ps;
    prime_translation("vertex", &vs, v);
    prime_translation("pixel", &ps, p);
    stream_pso(&vs, &ps, 1)
}

/// Lists for each of the most threads, closed.
pub(super) fn lists(pso: This) -> Vec<(usize, usize)> {
    (0..THREADS[1])
        .map(|_| {
            let a = allocator();
            let l = new_list(a, pso);
            assert_eq!(close(l), S_OK);
            (l as usize, a as usize)
        })
        .collect()
}

fn say(what: &str, call: &(dyn Fn(usize, usize) + Sync)) {
    let ns = THREADS.map(|n| format!("{:.0} ns on {n}", cost(n, call)));
    eprintln!("{what}: {}", ns.join(", "));
}

/// A number for call `i` of thread `t`, far from the last one's.
pub(super) fn far(t: usize, i: usize) -> usize {
    (i + t * 1009).wrapping_mul(0x9E37_79B1) >> 7
}

/// Prints what a draw and a dispatch cost whose stages are bound anew; asserts
/// that none is skipped, and nothing about time.
#[test]
fn gpu_vk_critpath_bench_binds() {
    if !in_vk() {
        return;
    }
    backend();
    victory_vk::addr::epoch::enable();
    let base = title() as u64;
    for i in 0..64u64 {
        crate::title_buffers::register(0xb000 + i as usize, base + i * 0x10000, 0x10000);
    }
    let heap = make_heap(4096, title() + 16 * MIB);
    let (tables, heap_of) = (heap.start, heap.this as usize);
    let mut rtv_memory = Vec::new();
    let rt = render_target(28);
    let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
    let before = counts();
    let scenes: Vec<usize> = (0..MOST).map(|n| scene_pso(n) as usize).collect();
    let bias: Vec<usize> = (0..MOST)
        .map(|n| bias_pso(format!("critical path {n}").as_bytes()) as usize)
        .collect();
    let draws = lists(scenes[0] as This);
    let dispatches = lists(bias[0] as This);
    for pipelines in [1, MOST] {
        let (psos, all) = (&scenes, &draws);
        say(
            &format!("a draw, two stages bound, {pipelines} pipelines"),
            &move |t, i| {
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
                set_pipeline(l, psos[x % pipelines] as This);
                graphics_constants(l, 0, &[(i & 1) as u32]);
                graphics_constants(l, 5, &[i as u32; 2]);
                graphics_table(l, 6, tables + (x % 4096 * 32) as u64);
                graphics_table(l, 7, tables + (x / 7 % 4096 * 32) as u64);
                draw_plain(l, 3);
                if i == CALLS - 1 {
                    assert_eq!(close(l), S_OK);
                }
            },
        );
        let (psos, all) = (&bias, &dispatches);
        say(
            &format!("a dispatch, two root views, {pipelines} pipelines"),
            &move |t, i| {
                let (l, a) = (all[t].0 as This, all[t].1 as This);
                if i == 0 {
                    assert_eq!(reset(l, a, psos[0] as This), S_OK);
                }
                let x = far(t, i);
                set_pipeline(l, psos[x % pipelines] as This);
                compute_srv(l, 3, base + (x % 4096) as u64 * 256);
                compute_uav(l, 2, base + 2 * MIB as u64 + (x / 7 % 4096) as u64 * 256);
                dispatch(l, 1, 1, 1);
                if i == CALLS - 1 {
                    assert_eq!(close(l), S_OK);
                }
            },
        );
    }
    let after = counts();
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    let made = (2 * 7 * (ROUNDS + 1) * CALLS) as u64;
    assert_eq!(after.draws - before.draws, made);
    assert_eq!(after.dispatches - before.dispatches, made);
    for (l, a) in draws.into_iter().chain(dispatches) {
        for o in [l, a] {
            assert_eq!(release(o as This), 0);
        }
    }
    for p in scenes.into_iter().chain(bias) {
        assert_eq!(release(p as This), 0);
    }
    for i in 0..64u64 {
        crate::title_buffers::unregister(0xb000 + i as usize, base + i * 0x10000);
    }
    assert_eq!(release(rt), 0);
    vvl_clean();
}

/// Prints what the first draw of a recording with a pipeline costs, as each of
/// [`MOST`] is met once a list, by whether the pipelines keep their facts; asserts
/// that what they keep is what would be found, and nothing about time.
#[test]
fn gpu_vk_critpath_bench_first_draws() {
    use crate::vklist::draw::{KEPT, kept_is_found};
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
    let before = counts();
    let psos: Vec<usize> = (0..MOST).map(|n| scene_pso(n) as usize).collect();
    let lists = lists(psos[0] as This);
    // One list of a draw a pipeline: ns a draw. `lines`: other work, that takes
    // the caches as the title's does.
    let list = |t: usize, round: usize, lines: &mut [u64]| {
        let (l, a) = (lists[t].0 as This, lists[t].1 as This);
        lines.iter_mut().step_by(8).for_each(|x| *x += 1);
        assert_eq!(reset(l, a, psos[0] as This), S_OK);
        set_heaps(l, &[heap_of as This]);
        set_targets(l, &handle);
        set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
        set_scissor(l, [0, 0, 64, 64]);
        set_topology(l, 4);
        let from = Instant::now();
        for i in 0..MOST {
            // (Odd: each once.)
            set_pipeline(l, psos[(i * 311 + round) % MOST] as This);
            graphics_constants(l, 0, &[(i & 1) as u32]);
            graphics_constants(l, 5, &[i as u32; 2]);
            graphics_table(l, 6, tables + (i * 32) as u64);
            graphics_table(l, 7, tables + (i * 64) as u64);
            draw_plain(l, 3);
        }
        let ns = from.elapsed().as_nanos() as f64 / MOST as f64;
        assert_eq!(close(l), S_OK);
        ns
    };
    const LISTS: usize = 40;
    for threads in THREADS {
        let mut took = [const { Vec::new() }; 2];
        for turn in 0..6 {
            let how = turn % 2;
            KEPT.store(1 + how as u8, Relaxed);
            let list = &list;
            took[how].extend(std::thread::scope(|s| {
                let all: Vec<_> = (0..threads)
                    .map(|t| {
                        s.spawn(move || {
                            use windows_sys::Win32::System::Threading as th;
                            // SAFETY: the pseudo handle of the calling thread.
                            // (As in `cost`.)
                            unsafe {
                                th::SetThreadPriority(
                                    th::GetCurrentThread(),
                                    victory_mem::ceiling::FLOOR,
                                )
                            };
                            let mut lines = vec![1u64; (6 << 20) / 8];
                            (0..LISTS)
                                .map(|r| list(t, r, &mut lines))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                all.into_iter()
                    .flat_map(|t| t.join().unwrap())
                    .collect::<Vec<_>>()
            }));
        }
        let ns = took.map(|mut t| {
            t.sort_unstable_by(f64::total_cmp);
            t[t.len() / 4]
        });
        eprintln!(
            "a pipeline's first draw of a recording, on {threads}: {:.0} ns found, {:.0} ns kept",
            ns[0], ns[1]
        );
    }
    KEPT.store(0, Relaxed);
    assert!(psos.iter().all(|&p| kept_is_found(p as This)));
    let after = counts();
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    let made = THREADS.iter().sum::<usize>() * 6 * LISTS * MOST;
    assert_eq!(after.draws - before.draws, made as u64);
    for o in lists.into_iter().flat_map(|(l, a)| [l, a]).chain(psos) {
        assert_eq!(release(o as This), 0);
    }
    assert_eq!(release(rt), 0);
    vvl_clean();
}
