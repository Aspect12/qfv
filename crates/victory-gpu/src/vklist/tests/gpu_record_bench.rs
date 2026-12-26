//! What recording costs a title thread, by itself and beside others.

use super::*;
use std::sync::Barrier;

/// Calls a list records between Reset and Close, and lists a thread records.
const CALLS: usize = 400;
const LISTS: usize = 24;

/// The median time of a call, in ns, over the lists of `threads` threads that
/// record at once: `call(list, thread, i)` records call `i`.
fn per_call(threads: usize, pso: This, call: &(dyn Fn(This, usize, usize) + Sync)) -> f64 {
    let start = Barrier::new(threads);
    let (start, pso) = (&start, pso as usize);
    let mut took: Vec<f64> = std::thread::scope(|s| {
        let all: Vec<_> = (0..threads)
            .map(|t| {
                s.spawn(move || {
                    let pso = pso as This;
                    let a = allocator();
                    let l = new_list(a, pso);
                    assert_eq!(close(l), S_OK);
                    start.wait();
                    let took: Vec<f64> = (0..LISTS)
                        .map(|_| {
                            assert_eq!(reset(l, a, pso), S_OK);
                            let from = Instant::now();
                            for i in 0..CALLS {
                                call(l, t, i);
                            }
                            let ns = from.elapsed().as_nanos() as f64 / CALLS as f64;
                            assert_eq!(close(l), S_OK);
                            ns
                        })
                        .collect();
                    for o in [l, a] {
                        assert_eq!(release(o), 0);
                    }
                    took
                })
            })
            .collect();
        all.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    took.sort_unstable_by(f64::total_cmp);
    took[took.len() / 2]
}

/// `call` on 1 and on 4 threads, and the parts of its draw or dispatch as the
/// 10 s line splits them.
fn say(what: &str, pso: This, call: &(dyn Fn(This, usize, usize) + Sync)) {
    let split = || -> [u64; SP_N] { std::array::from_fn(|i| REC_SPLIT[i].load(Relaxed)) };
    let mut out = format!("{what}:");
    for threads in [1, 4] {
        let (before, clock, ticks) = (split(), Instant::now(), tsc());
        let ns = per_call(threads, pso, call);
        let per_ns = (tsc() - ticks) as f64 / clock.elapsed().as_nanos() as f64;
        let after = split();
        let d: [u64; SP_N] = std::array::from_fn(|i| after[i].saturating_sub(before[i]));
        let parts = |of: &[u64], n: u64| {
            let each = per_ns * f64::from(rec_time_every()) * n as f64;
            let all: Vec<String> = of
                .iter()
                .map(|&t| format!("{:.0}", t as f64 / each))
                .collect();
            all.join("/")
        };
        let parts = if d[SP_DISP_N] != 0 {
            parts(&dispatch_parts(&d), d[SP_DISP_N])
        } else {
            parts(&d[..SP_DRAW], d[SP_DRAW_N])
        };
        out += &format!(" {ns:.0} ns a call on {threads} ({parts})");
    }
    eprintln!("{out}");
}

#[test]
fn gpu_vk_p99_bench_recording_calls() {
    if !in_vk_with(&[("VICTORY_VK_REC_TIME_EVERY", "32")]) {
        return;
    }
    backend();
    let base = title() as u64;
    let bias = bias_pso(b"bench: bias");
    // The first 4 MiB are title buffers of 64 KiB, the rest is in none.
    let known = |register: bool| {
        for i in 0..64u64 {
            let (id, at) = (0xb000 + i as usize, base + i * 0x10000);
            if register {
                crate::title_buffers::register(id, at, 0x10000);
            } else {
                crate::title_buffers::unregister(id, at);
            }
        }
    };
    known(true);
    say("a dispatch with two other root views", bias, &|l, t, i| {
        compute_srv(l, 3, base + ((t * 131 + i) % 4096) as u64 * 256);
        let uav = base + 2 * MIB as u64 + ((t * 77 + i) % 4096) as u64 * 256;
        compute_uav(l, 2, uav);
        dispatch(l, 1, 1, 1);
    });
    let same = |srv: u64| {
        move |l: This, _: usize, i: usize| {
            if i == 0 {
                compute_srv(l, 3, srv);
                compute_uav(l, 2, base + 0x10000);
            }
            dispatch(l, 1, 1, 1);
        }
    };
    say("a dispatch as the one before", bias, &same(base));
    let unknown = same(base + 8 * MIB as u64);
    for off in [true, false] {
        UNKNOWN_OFF.store(off, Relaxed);
        say(
            &format!("the same with a view in no known buffer, kept {}", !off),
            bias,
            &unknown,
        );
    }
    known(false);
    let mut rtv_memory = Vec::new();
    let rt = render_target(28);
    let handle = make_rtv(rt, Some([28, 4, 0, 0, 0, 0]), &mut rtv_memory);
    let psos: Vec<usize> = (0..48)
        .map(|n| triangle_pso(&format!("bench {n}")) as usize)
        .collect();
    let first = psos[0] as This;
    for kinds in [1, 12, 48] {
        let asked = || REC_SPLIT[SP_PIPE_ASKED].load(Relaxed);
        let before = asked();
        let psos = &psos[..kinds];
        say(
            &format!("a draw with other constants, {kinds} pipelines in turn"),
            first,
            &|l, _, i| {
                if i == 0 {
                    set_targets(l, &handle);
                    set_viewport(l, [0.0, 0.0, 64.0, 64.0, 0.0, 1.0]);
                    set_scissor(l, [0, 0, 64, 64]);
                    set_topology(l, 4);
                }
                set_pipeline(l, psos[i % kinds] as This);
                full_triangle(l, [i as u32; 4]);
            },
        );
        let draws = 5 * LISTS * CALLS;
        eprintln!(
            "  the pool was asked for {:.1} % of the pipelines",
            (asked() - before) as f64 * 100.0 / draws as f64
        );
    }
    for p in [bias, rt] {
        assert_eq!(release(p), 0);
    }
    for p in psos {
        assert_eq!(release(p as This), 0);
    }
    vvl_clean();
}

/// The parts of a stage's bind by themselves, on one thread.
#[test]
fn gpu_vk_p99_bench_parts_of_a_bind() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let base = title() as u64;
    let mut side = new_side(std::ptr::null(), 0).expect("a side");
    let Side { snap, phase, .. } = &mut side;
    let Phase::Open(rec) = phase else {
        panic!("it records")
    };
    const N: u64 = 20_000;
    let time = |what: &str, f: &mut dyn FnMut(u64)| {
        let mut took: Vec<f64> = (0..9)
            .map(|_| {
                let from = Instant::now();
                (0..N).for_each(&mut *f);
                from.elapsed().as_nanos() as f64 / N as f64
            })
            .collect();
        took.sort_unstable_by(f64::total_cmp);
        eprintln!("{what}: {:.0} ns", took[4]);
    };
    let at = |i: u64| base + (i * 131 % 4096) * 256;
    // As many homes as a title has, and views in three of them or in any.
    let mut homes_of_a_title = homes::tests::table(6000);
    let any = homes::tests::addresses(6000, 4096);
    for off in [true, false] {
        homes::tests::OFF.store(off, Relaxed);
        let t = &mut homes_of_a_title;
        let three = format!("resolve in three of 6,000 homes, kept {}", !off);
        time(&three, &mut |i| {
            let at = any[0] & !0x1f_ffff | (i % 3) << 21 | (i * 256) & 0xf_ffff;
            std::hint::black_box(homes::resolve(b, t, at, None).is_ok());
        });
        let all = format!("resolve in any of them, kept {}", !off);
        time(&all, &mut |i| {
            let at = any[(i % 4096) as usize] & !0x10_0000;
            std::hint::black_box(homes::resolve(b, t, at, None).is_ok());
        });
    }
    time("resolve", &mut |i| {
        std::hint::black_box(b.resolve(snap, at(i), None).is_ok());
    });
    time("extent", &mut |i| {
        std::hint::black_box(crate::title_buffers::extent(at(i)));
    });
    time("note_named_as", &mut |i| {
        rec.note_named_as(Range::new(at(i), 4096), "root-cbv");
    });
    time("note_gpu_write_as", &mut |i| {
        rec.note_gpu_write_as(Range::new(at(i), 4096), "root-uav");
    });
    time("note_root_unknown", &mut |i| {
        crate::vk_tex::sparse_dup::note_root_unknown(at(i), 4096, "0123456789abcdef");
    });
    time("set_root_view_range", &mut |i| {
        rec.set_root_view_range(Bind::Compute, Stage::Compute, 0, at(i), 4096);
    });
    let data: Vec<UserData> = (0..8).map(|i| user(i, 0, RootType::Constants, i)).collect();
    let roots = [Root::Constants(vec![7; 8])];
    time("user_words of 8 constants", &mut |_| {
        let w = user_words(
            &data,
            8,
            std::hint::black_box(&roots),
            |_| None,
            |_| None,
            None,
        );
        std::hint::black_box(w.is_ok());
    });
    let mut words = Words::default();
    time("the same in place", &mut |_| {
        let roots = std::hint::black_box(&roots);
        let w = user_words_into(&mut words, &data, 8, roots, |_| None, |_| None, None);
        std::hint::black_box(w.is_ok());
    });
    time("set_user_data", &mut |i| {
        rec.set_user_data(Bind::Compute, Stage::Compute, 0, &[i as u32; 8]);
    });
    drop(side);
    vvl_clean();
}

// A dispatch's stage with a view in no known title buffer is bound once for as long as that
// is so, again once the title has made a buffer there, and writes what it should.
#[test]
fn gpu_vk_a_stage_with_an_unknown_view_is_kept_until_a_buffer_holds_it() {
    if !in_vk() {
        return;
    }
    backend();
    let base = title();
    let (src, dst) = (base + 0x50000, base + 0x60000);
    put_words(src, &(0..32).map(|i| 0x1000 + i).collect::<Vec<_>>());
    crate::title_buffers::register(0x71, dst as u64, 0x1000);
    let pso = bias_pso(b"unknown view: bias");
    let a = allocator();
    let l = new_list(a, pso);
    let binds = || COUNTS[C::StageBinds as usize].load(Relaxed);
    let recorded = |made_meanwhile: bool| {
        put_words(dst, &[0xdead_beef; 8]);
        let before = binds();
        compute_srv(l, 3, src as u64 + 4);
        compute_uav(l, 2, dst as u64);
        dispatch(l, 1, 1, 1);
        dispatch(l, 1, 1, 1);
        if made_meanwhile {
            crate::title_buffers::register(0x72, src as u64, 0x1000);
        }
        dispatch(l, 1, 1, 1);
        dispatch(l, 1, 1, 1);
        assert_eq!(close(l), S_OK);
        run(&[l]);
        let bound = binds() - before;
        assert_eq!(
            get_words(dst, 8),
            (0..8).map(|i| 0x1001 + i).collect::<Vec<_>>()
        );
        assert_eq!(reset(l, a, pso), S_OK);
        bound
    };
    assert_eq!(recorded(false), 1);
    UNKNOWN_OFF.store(true, Relaxed);
    assert_eq!(recorded(false), 4, "as before");
    UNKNOWN_OFF.store(false, Relaxed);
    assert_eq!(recorded(true), 2, "once more, for the buffer");
    crate::title_buffers::unregister(0x72, src as u64);
    crate::title_buffers::unregister(0x71, dst as u64);
    assert_eq!(close(l), S_OK);
    for o in [l, a, pso] {
        assert_eq!(release(o), 0);
    }
    vvl_clean();
}
