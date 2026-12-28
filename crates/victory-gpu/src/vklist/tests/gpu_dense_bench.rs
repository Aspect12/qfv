//! What a dense scene's recording threads do most, by itself and on six
//! threads at once: views of placed memory and constants made, and indexed
//! `ExecuteIndirect` draws of many pipelines.

use super::*;
use std::hint::black_box;
use std::sync::Barrier;

const THREADS: [usize; 2] = [1, 6];

/// The calling thread at the priority of the title's job threads: one below it
/// is raised at each lock (`descriptor::ceiling`), by two system calls.
fn as_a_job_thread() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: the pseudo handle of the calling thread.
    let set = unsafe { SetThreadPriority(GetCurrentThread(), victory_mem::ceiling::FLOOR) };
    assert_ne!(set, 0);
}

/// What a call takes, in ns, when `threads` threads make `calls` each a round:
/// `call(thread, i)`. The lower quartile over runs of 250 calls (some 0.1 ms):
/// one in which the thread lost its processor to something else is passed over.
fn cost(threads: usize, calls: usize, call: &(dyn Fn(usize, usize) + Sync)) -> f64 {
    const ROUNDS: usize = 24;
    const RUN: usize = 250;
    let start = &Barrier::new(threads);
    let mut took: Vec<f64> = std::thread::scope(|s| {
        let all: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    as_a_job_thread();
                    let mut took = Vec::new();
                    for round in 0..=ROUNDS {
                        start.wait();
                        for run in 0..calls / RUN {
                            let from = Instant::now();
                            for i in run * RUN..(run + 1) * RUN {
                                call(t, i);
                            }
                            // The first round finds everything new.
                            if round != 0 {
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

fn say(what: &str, calls: usize, call: &(dyn Fn(usize, usize) + Sync)) {
    let ns = THREADS.map(|n| format!("{:.0} ns on {n}", cost(n, calls, call)));
    eprintln!("{what}: {}", ns.join(", "));
}

/// A place in `0..n` for call `i` of thread `t`, far from the last one's.
fn place(t: usize, i: usize, n: usize) -> usize {
    ((i + t * 1009).wrapping_mul(0x9E37_79B1) >> 7) % n
}

/// A structured view of a placed buffer: every `n` another shape (the
/// buffer's length is part of it, as a model's buffers have).
pub(super) fn buffer_view(n: usize, at: u64) -> ([u32; 14], [u32; 16]) {
    let mut resource = [0u32; 14];
    (resource[0], resource[4], resource[6], resource[7]) = (1, 4096 + n as u32 * 16, 1, 0x1_0001);
    (resource[9], resource[11]) = (1, 1);
    let mut view = [0u32; 16];
    (view[1], view[2], view[6], view[7]) = (1, 0x1688, 256 + n as u32, 16);
    (view[10], view[11]) = (at as u32, (at >> 32) as u32);
    (resource, view)
}

/// Prints what making a view costs; asserts nothing about time.
#[test]
fn gpu_vk_dense_bench_views() {
    if !in_vk_with(&[(
        "VICTORY_CPU_TOPOLOGY",
        "lps=12,cores=6,home=6,domains=1,asym=0",
    )]) {
        return;
    }
    backend();
    const SLOTS: usize = 8192;
    const CALLS: usize = 5_000;
    // The memory of the views: below 1 TiB, as the title's is.
    let data = low_title() as u64;
    // (As a run after its first descriptor sync.)
    victory_vk::addr::epoch::enable();
    let heap = make_heap(SLOTS as u32 * 6, title());
    let cpu = vec![[0u32; 8]; SLOTS * 6];
    let cpu = cpu.as_ptr() as u64;
    let slot = |t: usize, i: usize| ((t * SLOTS + i % SLOTS) * 32) as u64;
    for shapes in [64, 3_000, 40_000] {
        let views: Vec<_> = (0..shapes)
            .map(|n| buffer_view(n, data + (n % 4096) as u64 * 256))
            .collect();
        for (what, base) in [("a CPU heap", cpu), ("the shader-visible heap", heap.start)] {
            say(
                &format!("a placed buffer's view ({shapes} shapes) into {what}"),
                CALLS,
                &|t, i| {
                    let (resource, view) = &black_box(views[place(t, i, shapes)]);
                    crate::descriptor::create_placed_srv(
                        std::ptr::null(),
                        resource,
                        view,
                        base + slot(t, i),
                    );
                },
            );
        }
    }
    for textures in [200, 3_000, 20_000] {
        let views: Vec<_> = (0..textures as u32)
            .map(|n| {
                let mut resource = [0u32; 14];
                (resource[0], resource[4], resource[6]) = (3, 1024, 1024);
                (resource[7], resource[8], resource[9]) = (1 | 11 << 16, 98, 1);
                let mut view = [0u32; 16];
                (view[0], view[1], view[2], view[5]) = (98, 4, 0x1688, 11);
                // A texture handle (`vk_tex::mips::is_handle`).
                (view[10], view[11]) = (n, 1 << 30 | 1);
                (resource, view)
            })
            .collect();
        say(
            &format!("a view at one of {textures} texture handles into a CPU heap"),
            CALLS,
            &|t, i| {
                let (resource, view) = &black_box(views[place(t, i, textures)]);
                crate::descriptor::create_placed_srv(
                    std::ptr::null(),
                    resource,
                    view,
                    cpu + slot(t, i),
                );
            },
        );
        say(
            &format!("a look at one of {textures} such views"),
            CALLS,
            &|t, i| {
                let at = cpu + slot(t, place(t + 3, i, SLOTS));
                black_box(crate::descriptor::view(at).is_some());
            },
        );
    }
    say(
        "a constant buffer's view into the shader-visible heap",
        CALLS,
        &|t, i| {
            let at = data + place(t, i, 4096) as u64 * 256;
            let desc = [at as u32, (at >> 32) as u32, 256, 0];
            crate::descriptor::create_cbv(std::ptr::null(), &desc, heap.start + slot(t, i));
        },
    );
    vvl_clean();
}

/// `ID3D12GraphicsCommandList` calls the other tests have no use for.
pub(super) fn execute_indirect(l: This, signature: This, arguments: This, offset: u64) {
    slot::<extern "system" fn(This, This, u32, This, u64, This, u64)>(l, 0x1d8)(
        l,
        signature,
        1,
        arguments,
        offset,
        std::ptr::null(),
        0,
    );
}

/// A buffer of 64 KiB of title memory at `at`.
pub(super) fn buffer(at: usize) -> This {
    let mut desc = [0u32; 14];
    (desc[0], desc[4], desc[6], desc[7]) = (1, 0x1_0000, 1, 0x1_0001);
    (desc[9], desc[11]) = (1, 1);
    let mut out: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(
            This,
            u64,
            *const [u32; 14],
            u32,
            *const u8,
            *const Iid,
            *mut This,
        ) -> HRESULT,
    >(dev(), 0x428);
    let iid = &crate::resource::PAGEABLE_IIDS[0];
    let hr = create(
        dev(),
        at as u64,
        &desc,
        u32::MAX,
        std::ptr::null(),
        iid,
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

fn draw_signature() -> This {
    signature(1, 20)
}

/// A signature of one argument of type `kind` at `stride`.
pub(super) fn signature(kind: u32, stride: u32) -> This {
    #[repr(C)]
    struct Desc {
        stride: u32,
        count: u32,
        arguments: *const [u32; 4],
        nodes: u32,
    }
    let one = [kind, 0, 0, 0];
    let desc = Desc {
        stride,
        count: 1,
        arguments: &one,
        nodes: 0,
    };
    let mut out: This = std::ptr::null();
    let create = slot::<
        extern "system" fn(This, *const Desc, This, *const Iid, *mut This) -> HRESULT,
    >(dev(), 0x148);
    let iid = &crate::signature::SIGNATURE_IIDS[0];
    assert_eq!(create(dev(), &desc, std::ptr::null(), iid, &mut out), S_OK);
    out
}

/// Prints what an indexed `ExecuteIndirect` costs with the state calls before
/// it; asserts that none is skipped, and nothing about time.
#[test]
fn gpu_vk_dense_bench_indirect_draws() {
    if !in_vk() {
        return;
    }
    backend();
    const DRAWS: usize = 1500;
    let mut rtv_memory = Vec::new();
    let rt = render_target(28);
    let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
    let psos: Vec<usize> = (0..192)
        .map(|n| triangle_pso(&format!("dense {n}")) as usize)
        .collect();
    let (arguments, signature) = (buffer(title() + MIB) as usize, draw_signature() as usize);
    let index = title();
    let before = counts();
    for (pipelines, each) in [(1, 1), (48, 1), (192, 1), (192, 4)] {
        let lists: Vec<(usize, usize)> = (0..THREADS[1])
            .map(|_| {
                let (a, pso) = (allocator(), psos[0] as This);
                let l = new_list(a, pso);
                assert_eq!(close(l), S_OK);
                (l as usize, a as usize)
            })
            .collect();
        let (psos, lists) = (&psos, &lists);
        let list = move |t: usize, i: usize| {
            let (l, a) = (lists[t].0 as This, lists[t].1 as This);
            if i == 0 {
                assert_eq!(reset(l, a, psos[0] as This), S_OK);
                set_targets(l, &handle);
                set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
                set_scissor(l, [0, 0, 64, 64]);
                set_topology(l, 4);
                let view = IndexView {
                    address: index as u64,
                    size: 4096,
                    format: 57,
                };
                slot::<extern "system" fn(This, *const IndexView)>(l, 0x178)(l, &view);
            }
            if i % each == 0 {
                // Each thread in an order of its own, as passes have it.
                let p = place(t, i / each, 1 << 20) % pipelines;
                set_pipeline(l, psos[p] as This);
            }
            graphics_constants(l, 0, &[0]);
            graphics_constants(l, 1, &[i as u32; 4]);
            let at = (i % 1024 * 20) as u64;
            execute_indirect(l, signature as This, arguments as This, at);
            if i == DRAWS - 1 {
                assert_eq!(close(l), S_OK);
            }
        };
        say(
            &format!("an indirect draw, {pipelines} pipelines, another every {each}"),
            DRAWS,
            &list,
        );
        for &(l, a) in lists {
            for o in [l, a] {
                assert_eq!(release(o as This), 0);
            }
        }
    }
    let after = counts();
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    // (Four kinds, on one thread and on six, 25 rounds each.)
    assert_eq!(after.draws - before.draws, (4 * 7 * 25 * DRAWS) as u64);
    for p in psos.into_iter().chain([signature, arguments]) {
        assert_eq!(release(p as This), 0);
    }
    assert_eq!(release(rt), 0);
    vvl_clean();
}

/// Prints what a dispatch and an indirect one cost with two root views set before
/// it, and with a barrier after it; asserts that none is skipped, and nothing about
/// time.
#[test]
fn gpu_vk_dense_bench_dispatches() {
    if !in_vk() {
        return;
    }
    backend();
    const CALLS: usize = 1000;
    let base = title() as u64;
    for i in 0..64u64 {
        crate::title_buffers::register(0xb000 + i as usize, base + i * 0x10000, 0x10000);
    }
    let psos: Vec<usize> = (0..48)
        .map(|n| bias_pso(format!("dense dispatch {n}").as_bytes()) as usize)
        .collect();
    let (arguments, sign) = (
        buffer(title() + 8 * MIB) as usize,
        signature(2, 12) as usize,
    );
    let before = counts();
    let kinds = [(false, false), (true, false), (false, true), (true, true)];
    for (indirect, barrier) in kinds {
        let lists: Vec<(usize, usize)> = (0..THREADS[1])
            .map(|_| {
                let a = allocator();
                let l = new_list(a, psos[0] as This);
                assert_eq!(close(l), S_OK);
                (l as usize, a as usize)
            })
            .collect();
        let (psos, all) = (&psos, &lists);
        let list = move |t: usize, i: usize| {
            let (l, a) = (all[t].0 as This, all[t].1 as This);
            if i == 0 {
                assert_eq!(reset(l, a, psos[0] as This), S_OK);
            }
            set_pipeline(l, psos[place(t, i, 1 << 20) % 48] as This);
            compute_srv(l, 3, base + place(t, i, 4096) as u64 * 256);
            let uav = base + 2 * MIB as u64 + place(t + 9, i, 4096) as u64 * 256;
            compute_uav(l, 2, uav);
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
        };
        let what = if indirect {
            "an indirect dispatch"
        } else {
            "a dispatch"
        };
        let and = if barrier { " and a barrier" } else { "" };
        say(
            &format!("{what} with two other root views{and}, 48 pipelines"),
            CALLS,
            &list,
        );
        for (l, a) in lists {
            for o in [l, a] {
                assert_eq!(release(o as This), 0);
            }
        }
    }
    let after = counts();
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    let made = (kinds.len() * 7 * 25 * CALLS) as u64;
    assert_eq!(after.dispatches - before.dispatches, made);
    for i in 0..64u64 {
        crate::title_buffers::unregister(0xb000 + i as usize, base + i * 0x10000);
    }
    for p in psos.into_iter().chain([sign, arguments]) {
        assert_eq!(release(p as This), 0);
    }
    vvl_clean();
}

/// An unordered access view that a program uses, at `offset` dwords of the table of
/// root `slot`.
pub(super) fn table_uav(slot: u8, offset: u32) -> victory_shader::UsedResource {
    victory_shader::UsedResource {
        kind: victory_shader::ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: offset,
        lower_bound: 0,
        stride: 0,
        dwords: 8,
        user_data: 0,
        slot,
    }
}

/// Prints what a dispatch costs that writes a texture and three buffers through a
/// table, another table before each of them; asserts that none is skipped, and
/// nothing about time.
#[test]
fn gpu_vk_dense_bench_dispatches_through_tables() {
    if !in_vk() {
        return;
    }
    backend();
    const CALLS: usize = 1000;
    const TABLES: u32 = 256;
    let base = title();
    let heap = make_heap(TABLES * 4, base);
    // Written by its views' table: a buffer the shader stores to, two more and a
    // placed texture (as nearly all of the title's are).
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
    let psos: Vec<usize> = (0..48)
        .map(|n| {
            let name = format!("dense tables {n}").into_bytes();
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
    let before = counts();
    let lists: Vec<(usize, usize)> = (0..THREADS[1])
        .map(|_| {
            let a = allocator();
            let l = new_list(a, psos[0] as This);
            assert_eq!(close(l), S_OK);
            (l as usize, a as usize)
        })
        .collect();
    let (all, pipes, heap_of) = (&lists, &psos, heap.this as usize);
    let tables = heap.start;
    say(
        "a dispatch with a texture and three buffers in a table, 48 pipelines",
        CALLS,
        &move |t, i| {
            let (l, a) = (all[t].0 as This, all[t].1 as This);
            if i == 0 {
                assert_eq!(reset(l, a, pipes[0] as This), S_OK);
                set_heaps(l, &[heap_of as This]);
                compute_uav(l, 2, base as u64 + 0x30000);
            }
            set_pipeline(l, pipes[place(t, i, 1 << 20) % 48] as This);
            compute_constants(l, 0, &[i as u32, 100, 1000]);
            let table = place(t + 5, i, TABLES as usize) as u64;
            compute_table(l, 1, tables + table * 4 * 32);
            dispatch(l, 1, 1, 1);
            if i == CALLS - 1 {
                assert_eq!(close(l), S_OK);
            }
        },
    );
    let after = counts();
    assert_eq!(after.skipped, before.skipped, "nothing skipped");
    assert_eq!(after.dispatches - before.dispatches, 7 * 25 * CALLS as u64);
    for (l, a) in lists {
        for o in [l, a] {
            assert_eq!(release(o as This), 0);
        }
    }
    for p in psos {
        assert_eq!(release(p as This), 0);
    }
    vvl_clean();
}
