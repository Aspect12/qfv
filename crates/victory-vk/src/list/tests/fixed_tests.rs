//! `VICTORY_VK_DYNAMIC_PSO` on the card: lists of draws whose pipelines share
//! one handle leave the same colours, depths and stencil as with a baked
//! pipeline for each, and what a change of pipeline costs either way.

use std::time::{Duration, Instant};

use super::*;
use crate::shader::pipeline::StencilFace;
use crate::shader::pipeline::fixed::FixedState;

type Change = fn(&mut GraphicsKey);

fn spirv(w: &[u32]) -> Arc<Spirv> {
    Arc::new(Spirv {
        words: w.to_vec(),
        wave_size: 0,
    })
}

fn tri_programs() -> Vec<(Stage, Arc<Spirv>, RootLayout)> {
    let root = |user, base| RootLayout {
        user_data_words: user,
        push_base: base,
        ..Default::default()
    };
    vec![
        (Stage::Vertex, spirv(TRI_VERT), root(2, 0)),
        (Stage::Pixel, spirv(TRI_FRAG), root(4, 16)),
    ]
}

/// The triangle with `key` from `pool`, its last form (a fast link comes first,
/// under another handle).
fn tri_of(pool: &CompilePool, key: &GraphicsKey) -> Pipeline {
    let t = pool.graphics(key, tri_programs());
    loop {
        let p = pool.wait(t).unwrap();
        if p.optimised {
            return p;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The same through a mesh program; `None` on a card without them.
fn mesh_of(dev: &Device, pool: &CompilePool, key: &GraphicsKey) -> Option<Pipeline> {
    (dev.feats.mesh.mesh_shader == vk::TRUE).then_some(())?;
    let root = |user, base| RootLayout {
        user_data_words: user,
        push_base: base,
        ..Default::default()
    };
    let mut key = key.clone();
    key.stages[0] = (Stage::Mesh, [3; 32]);
    let programs = vec![
        (Stage::Mesh, spirv(TRI_MESH), root(2, 0)),
        (Stage::Pixel, spirv(TRI_FRAG), root(4, 16)),
    ];
    let t = pool.graphics(&key, programs);
    loop {
        let p = pool.wait(t).unwrap();
        if p.optimised {
            return Some(p);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A pool beside the world's, with the switch as `dynamic` says.
fn pool(dev: &Device, w: &World, dynamic: bool) -> CompilePool {
    let cache = Arc::new(Cache::open(&w.dir).unwrap());
    CompilePool::new_with(dev, w.layouts.clone(), cache, 1, dynamic).unwrap()
}

/// A stream of numbers below `n`.
fn numbers(seed: u64) -> impl FnMut(u32) -> u32 {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move |n| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) % u64::from(n)) as u32
    }
}

/// `key()` into a depth and stencil target of `format`, its state by `seed`.
fn some_key(format: vk::Format, seed: u64) -> GraphicsKey {
    let mut n = numbers(seed);
    let mut k = key();
    (k.depth_format, k.stencil_format) = (format, format);
    let r = &mut k.raster;
    r.cull = vk::CullModeFlags::from_raw([0, 0, 1, 2][n(4) as usize]);
    r.front_ccw = n(2) == 0;
    if n(3) == 0 {
        let constant = [-3_000_000.0f32, 1000.0, 3_000_000.0][n(3) as usize];
        let clamp = [0.0f32, 0.01, -0.01][n(3) as usize];
        r.depth_bias = Some((constant.to_bits(), clamp.to_bits(), 1.0f32.to_bits()));
        // Its state stays baked, and that of the ones beside it does not.
        // (No other meaning on a card with D24S8.)
        r.depth_bias_d24 = crate::shader::pipeline::d24_bias().is_none() && n(3) == 0;
    }
    let d = &mut k.depth_stencil;
    if n(4) != 0 {
        d.depth_test = true;
        d.depth_write = n(3) != 0;
        d.depth_compare = vk::CompareOp::from_raw(n(8) as i32);
    }
    d.depth_bounds_test = n(4) == 0;
    if n(2) == 0 {
        let mut face = || StencilFace {
            fail: vk::StencilOp::from_raw(n(8) as i32),
            pass: vk::StencilOp::from_raw(n(8) as i32),
            depth_fail: vk::StencilOp::from_raw(n(8) as i32),
            compare: vk::CompareOp::from_raw(n(8) as i32),
        };
        let front = face();
        let back = face();
        d.stencil = Some((front, if n(3) == 0 { front } else { back }));
        d.stencil_read_mask = [0xFF, 0x0F, 0x31][n(3) as usize];
        d.stencil_write_mask = [0xFF, 0xF0, 0x11][n(3) as usize];
    }
    k.strip_cut = n(2) == 0;
    k
}

/// A depth and stencil target of the world's size, with its memory.
fn depth_target(dev: &Device, format: vk::Format) -> (DepthTarget, vk::DeviceMemory) {
    let d = &dev.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: W,
            height: H,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        );
    // SAFETY: valid create infos; the caller destroys them.
    let (image, mem, view) = unsafe {
        let image = d.create_image(&ci, None).unwrap();
        let req = d.get_image_memory_requirements(image);
        let ty = dev
            .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .unwrap();
        let ai = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(ty);
        let mem = d.allocate_memory(&ai, None).unwrap();
        d.bind_image_memory(image, mem, 0).unwrap();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(crate::tex::image_aspect(format))
            .level_count(1)
            .layer_count(1);
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(range);
        (image, mem, d.create_image_view(&ci, None).unwrap())
    };
    let prelude = crate::sync::Prelude::default();
    prelude.add_image(image, crate::tex::image_aspect(format), true);
    dev.once(|cb| prelude.record(d, cb)).unwrap();
    let t = DepthTarget {
        view,
        image,
        format,
        extent: vk::Extent2D {
            width: W,
            height: H,
        },
        layers: 1,
        mip: 0,
        first_layer: 0,
        read_only: false,
    };
    (t, mem)
}

/// The depth words and stencil bytes of `t`.
fn depth_words(dev: &Device, w: &World, t: &DepthTarget) -> Vec<u32> {
    let mut r = w.recorder(dev);
    r.full_barrier();
    let region = |at, aspect| {
        vk::BufferImageCopy2::default()
            .buffer_offset(at)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: W,
                height: H,
                depth: 1,
            })
    };
    let n = u64::from(W * H) * 4;
    r.copy_image_to_buffer(
        w.back.buffer,
        t.image,
        &[
            region(0, vk::ImageAspectFlags::DEPTH),
            region(n, vk::ImageAspectFlags::STENCIL),
        ],
    );
    w.run(dev, r.finish().unwrap());
    let words = w.back.words()[..(n + n / 4) as usize / 4].to_vec();
    // (A D24 copy's top byte is undefined.)
    let mask = if t.format == vk::Format::D24_UNORM_S8_UINT {
        0xFF_FFFF
    } else {
        !0
    };
    let depth = words[..(W * H) as usize].iter().map(|w| w & mask);
    depth
        .chain(words[(W * H) as usize..].iter().copied())
        .collect()
}

/// The list of `seed` with `pipes`: cleared targets, then draws in different
/// parts of them at different depths. Returns every target's texels.
fn list(
    (w, dev): (&World, &Device),
    depth: &DepthTarget,
    pipes: &[Pipeline],
    lean: bool,
    seed: u64,
) -> (Vec<Vec<u32>>, u64) {
    let mut n = numbers(seed);
    let mut r = w.recorder(dev);
    r.lean = lean;
    for c in &w.colors {
        r.clear_color(c, [0.0; 4], &[]);
    }
    r.clear_depth(depth, Some(0.5), Some(0x35), &[]);
    r.full_barrier();
    setup(&mut r, w, 0);
    r.set_targets(&w.colors, Some(*depth));
    let cmds = r.w30_counts[W30_VK_CMDS];
    for i in 0..24 {
        // Now and then one that is set and not drawn with.
        let mut p = &pipes[0];
        for _ in 0..1 + n(5) / 4 {
            p = &pipes[n(pipes.len() as u32) as usize];
            r.set_pipeline(p);
        }
        let mesh = p.push[Stage::Mesh as usize].user_words != 0;
        let z = [0.3f32, 0.5, 0.501, 0.7][n(4) as usize];
        r.set_user_data(Bind::Graphics, Stage::Vertex, 0, &[z.to_bits()]);
        r.set_user_data(Bind::Graphics, Stage::Pixel, 0, &[i * 9 + 1, i, 7, i + 1]);
        r.set_scissors(&[half(n(5) as i32)]);
        r.set_topology(
            [
                vk::PrimitiveTopology::TRIANGLE_LIST,
                vk::PrimitiveTopology::TRIANGLE_STRIP,
            ][n(2) as usize],
        );
        r.set_stencil_ref(n(4) * 0x51);
        r.set_depth_bounds([0.0, 0.4][n(2) as usize], [0.6, 1.0][n(2) as usize]);
        if mesh {
            // (The mesh program's words lie where the vertex program's did.)
            r.set_user_data(Bind::Graphics, Stage::Mesh, 0, &[z.to_bits()]);
            r.dispatch_mesh(1, 1, 1);
        } else {
            r.draw(3, 1, 0, 0);
        }
        match n(12) {
            // Another pass; and all that a new command buffer needs.
            0 => r.full_barrier(),
            1 => {
                r.end_pass(PassEnd::External);
                r.st.reemit_all();
            }
            _ => {}
        }
    }
    let cmds = r.w30_counts[W30_VK_CMDS] - cmds;
    w.run(dev, r.finish().unwrap());
    let [a, b] = w.pixels(dev);
    (vec![a, b, depth_words(dev, w, depth)], cmds)
}

/// The lists of seeds below `most` with baked pipelines and with shared ones.
fn same_picture(
    on: (&World, &Device),
    depth: &DepthTarget,
    [baked, shared]: &[Vec<Pipeline>; 2],
    most: u64,
) {
    let mut seen = std::collections::HashSet::new();
    let mut cmds = [0; 2];
    for seed in 1..most {
        let (want, a) = list(on, depth, baked, true, seed);
        for lean in [true, false] {
            let (got, b) = list(on, depth, shared, lean, seed);
            assert_eq!(want, got, "{:?} list {seed}, lean {lean}", depth.format);
            cmds[1] += b;
        }
        cmds[0] += 2 * a;
        seen.insert(want);
    }
    assert!(seen.len() as u64 > most * 3 / 4, "the lists differ");
    let [a, b] = cmds;
    eprintln!("{:?}: commands baked {a}, shared {b}", depth.format);
}

/// The fast link of [`tri_of`]'s libraries; the caller destroys it.
fn fast_of(pool: &CompilePool, key: &GraphicsKey) -> Pipeline {
    pool.fast_link(key, tri_programs()).unwrap()
}

#[test]
fn vk_gpu_a_warm_makes_a_shared_pipeline_once() {
    use crate::shader::pipeline::Warmed;
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "fixed-warm");
    let format = vk::Format::D32_SFLOAT_S8_UINT;
    // (None whose state stays baked: another bias keeps no other key.)
    let keys = (1..60).map(|s| some_key(format, s));
    let keys: Vec<_> = keys.filter(|k| !k.raster.depth_bias_d24).collect();
    for dynamic in [false, true] {
        let p = pool(dev, &w, dynamic);
        let t = Instant::now();
        let warm = |k| p.warm_graphics(k, &tri_programs(), None).unwrap();
        let made = keys.iter().filter(|k| warm(k) != Warmed::Seen).count();
        eprintln!(
            "dynamic {dynamic}: {} keys, {made} made in {:.1} ms",
            keys.len(),
            t.elapsed().as_secs_f64() * 1e3
        );
        if dynamic {
            assert_eq!(made, 1);
            // What a run asks for is what was warmed.
            let first = p.wait(p.graphics(&keys[0], tri_programs())).unwrap();
            assert!(first.optimised, "found whole");
        } else {
            assert!(made > keys.len() / 2);
        }
        p.destroy(dev);
    }
    w.end(dev);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_shared_pipelines_draw_what_baked_ones_do() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "fixed-state");
    let _ = k.vvl_check();
    let formats = [
        crate::fmt::from_dxgi(45).unwrap().vk,
        vk::Format::D32_SFLOAT_S8_UINT,
    ];
    for format in formats {
        let (depth, mem) = depth_target(dev, format);
        let pools = [false, true].map(|on| pool(dev, &w, on));
        let keys: Vec<_> = (1..60).map(|s| some_key(format, s)).collect();
        let pipes = pools
            .each_ref()
            .map(|p| keys.iter().map(|k| tri_of(p, k)).collect::<Vec<_>>());
        // One handle for all of them but those that stay baked.
        for (k, p) in keys.iter().zip(&pipes[1]) {
            assert_eq!(p.fixed() == 0, k.raster.depth_bias_d24);
            assert_eq!(p.strip_cut, k.strip_cut);
        }
        let handles = |p: &[Pipeline]| {
            let shared = p.iter().filter(|p| p.fixed() != 0);
            let all: std::collections::HashSet<_> = shared.map(|p| p.pipeline).collect();
            all.len()
        };
        assert_eq!((handles(&pipes[0]), handles(&pipes[1])), (0, 1));
        same_picture((&w, dev), &depth, &pipes, 120);
        // As the libraries' fast link gives it.
        let fast: Vec<_> = keys.iter().map(|k| fast_of(&pools[1], k)).collect();
        same_picture((&w, dev), &depth, &[pipes[0].clone(), fast.clone()], 60);
        for p in fast {
            // SAFETY: idle; made by `fast_of` alone.
            unsafe { dev.device.destroy_pipeline(p.pipeline, None) };
        }
        // Mesh programs among vertex ones, whose topology and restart must
        // outlast them, with the switch on and off. (The picture is the baked
        // vertex programs'. A baked mesh pipeline that declared a dynamic
        // topology lost its bias, `fixed::states`.)
        for (on, p) in pools.iter().enumerate() {
            let mesh = keys.iter().map(|k| mesh_of(dev, p, k));
            if let Some(mesh) = mesh.collect::<Option<Vec<_>>>() {
                assert_eq!(handles(&mesh), on);
                let mixed = [pipes[0].repeat(2), [mesh, pipes[on].clone()].concat()];
                same_picture((&w, dev), &depth, &mixed, 90);
            }
        }
        for p in pools {
            p.destroy(dev);
        }
        // SAFETY: idle; ours.
        unsafe {
            dev.device.destroy_image_view(depth.view, None);
            dev.device.destroy_image(depth.image, None);
            dev.device.free_memory(mem, None);
        }
    }
    w.end(dev);
    k.vvl_check().unwrap();
}

#[test]
fn vk_gpu_a_shared_pipeline_is_bound_once() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "fixed-binds");
    let p = pool(dev, &w, true);
    let change = |f: Change| {
        let mut k = key();
        f(&mut k);
        tri_of(&p, &k)
    };
    let a = change(|_| {});
    let b = change(|k| k.raster.cull = vk::CullModeFlags::BACK);
    let other = change(|k| k.blend[1].write_mask = vk::ColorComponentFlags::empty());
    assert_eq!(a.pipeline, b.pipeline);
    assert_ne!(a.pipeline, other.pipeline);
    for lean in [true, false] {
        let mut r = w.recorder(dev);
        r.lean = lean;
        setup(&mut r, &w, 0);
        let mut cmds = |p: &[&Pipeline]| {
            for p in p {
                r.set_pipeline(p);
            }
            let before = r.w30_counts[W30_VK_CMDS];
            r.draw(3, 1, 0, 0);
            r.w30_counts[W30_VK_CMDS] - before
        };
        cmds(&[&a]);
        assert_eq!(cmds(&[&a]), 1, "the draw alone");
        assert_eq!(cmds(&[&b]), 2, "and its culling");
        assert_eq!(cmds(&[&a, &b]), 1, "back before a draw");
        assert_eq!(cmds(&[&other, &b]), 1, "never bound");
        assert_eq!(cmds(&[&other]), 3, "a bind and its culling");
        assert_eq!(cmds(&[&a]), 2, "a bind");
        w.run(dev, r.finish().unwrap());
    }
    p.destroy(dev);
    w.end(dev);
    k.vvl_check().unwrap();
}

/// The mean over `threads` threads of the least ns a round of `call` took.
fn ns_each(
    (w, dev): (&World, &Device),
    threads: usize,
    call: &(dyn Fn(&mut Recorder, usize) + Sync),
) -> f64 {
    const CALLS: usize = 3000;
    let until = Instant::now() + Duration::from_millis(150);
    let one = || {
        let mut best = f64::MAX;
        while Instant::now() < until {
            let mut r = w.recorder(dev);
            setup(&mut r, w, 0);
            r.draw(3, 1, 0, 0);
            let t = Instant::now();
            for i in 0..CALLS {
                call(&mut r, i);
                r.fence_log.clear();
                r.exact_log.clear();
            }
            best = best.min(t.elapsed().as_nanos() as f64 / CALLS as f64);
        }
        best
    };
    std::thread::scope(|s| {
        let all: Vec<_> = (0..threads).map(|_| s.spawn(one)).collect();
        all.into_iter().map(|t| t.join().unwrap()).sum::<f64>() / threads as f64
    })
}

/// Prints what a draw takes after a change to a pipeline that differs in some
/// state, baked and shared; asserts nothing about time.
#[test]
fn vk_gpu_p99_bench_shared_pipelines() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    let w = world(dev, "fixed-cost");
    let pools = [false, true].map(|on| pool(dev, &w, on));
    fn stencil(k: &mut GraphicsKey, op: vk::StencilOp) {
        let f = StencilFace {
            fail: op,
            pass: op,
            depth_fail: op,
            compare: vk::CompareOp::ALWAYS,
        };
        k.depth_stencil.stencil = Some((f, f));
    }
    // Each: two keys that differ in it.
    let cases: [(&str, [Change; 2]); 9] = [
        ("nothing", [|_| {}, |_| {}]),
        (
            "culling",
            [|_| {}, |k| k.raster.cull = vk::CullModeFlags::BACK],
        ),
        (
            "culling and winding",
            [
                |_| {},
                |k| {
                    k.raster.cull = vk::CullModeFlags::BACK;
                    k.raster.front_ccw = true;
                },
            ],
        ),
        (
            "depth write",
            [
                |k| k.depth_stencil.depth_test = true,
                |k| {
                    k.depth_stencil.depth_test = true;
                    k.depth_stencil.depth_write = true;
                },
            ],
        ),
        (
            "depth test, write and comparison",
            [
                |k| k.depth_stencil.depth_test = true,
                |k| {
                    k.depth_stencil.depth_test = false;
                    k.raster.depth_bias = Some((1, 0, 0));
                },
            ],
        ),
        (
            "a bias's values",
            [
                |k| k.raster.depth_bias = Some((1, 0, 0)),
                |k| k.raster.depth_bias = Some((2, 0, 0)),
            ],
        ),
        (
            "stencil operations",
            [
                |k| stencil(k, vk::StencilOp::KEEP),
                |k| stencil(k, vk::StencilOp::REPLACE),
            ],
        ),
        (
            "the program too",
            [
                |k| k.stages[1].1 = [7; 32],
                |k| k.raster.cull = vk::CullModeFlags::BACK,
            ],
        ),
        ("the program only", [|k| k.stages[1].1 = [7; 32], |_| {}]),
    ];
    for (what, changes) in cases {
        let mut out = format!("{what}:");
        let two = pools.each_ref().map(|p| {
            changes.map(|f| {
                let mut k = key();
                f(&mut k);
                tri_of(p, &k)
            })
        });
        for threads in [1, 6] {
            let mut best = [f64::MAX; 2];
            for _ in 0..4 {
                for (best, two) in best.iter_mut().zip(&two) {
                    let call = |r: &mut Recorder, i: usize| {
                        r.set_pipeline(&two[i & 1]);
                        r.draw(3, 1, 0, 0);
                    };
                    *best = best.min(ns_each((&w, dev), threads, &call));
                }
            }
            out += &format!(" on {threads}: {:.0} -> {:.0} ns;", best[0], best[1]);
        }
        eprintln!("{out}");
    }
    eprintln!("a state: {} bytes", size_of::<FixedState>());
    for p in pools {
        p.destroy(dev);
    }
    w.end(dev);
}

/// `TRI_VERT`'s triangle from a mesh program. glslang 16.6 on t3
/// (`-V --target-env vulkan1.3 -x`):
///
/// ```glsl
/// #version 460
/// #extension GL_EXT_mesh_shader : require
/// layout(local_size_x = 1) in;
/// layout(triangles, max_vertices = 3, max_primitives = 1) out;
/// layout(push_constant) uniform P { uint v[2]; } p;
/// void main() {
///     SetMeshOutputsEXT(3, 1);
///     for (int i = 0; i < 3; i++) {
///         vec2 pos = vec2((i << 1) & 2, i & 2);
///         gl_MeshVerticesEXT[i].gl_Position = vec4(pos * 2.0 - 1.0, uintBitsToFloat(p.v[0]), 1.0);
///     }
///     gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
/// }
/// ```
const TRI_MESH: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000004a, 0x00000000, 0x00020011, 0x000014a3, 0x0006000a,
    0x5f565053, 0x5f545845, 0x6873656d, 0x6168735f, 0x00726564, 0x0006000b, 0x00000001, 0x4c534c47,
    0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x000014f5,
    0x00000004, 0x6e69616d, 0x00000000, 0x00000029, 0x00000035, 0x00000044, 0x0006014b, 0x00000004,
    0x00000026, 0x00000007, 0x00000007, 0x00000007, 0x00040010, 0x00000004, 0x0000001a, 0x00000003,
    0x00040010, 0x00000004, 0x00001496, 0x00000001, 0x00030010, 0x00000004, 0x000014b2, 0x00030003,
    0x00000002, 0x000001cc, 0x00060004, 0x455f4c47, 0x6d5f5458, 0x5f687365, 0x64616873, 0x00007265,
    0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x0000000b, 0x00000069, 0x00030005,
    0x00000019, 0x00736f70, 0x00070005, 0x00000026, 0x4d5f6c67, 0x50687365, 0x65567265, 0x78657472,
    0x00545845, 0x00060006, 0x00000026, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006,
    0x00000026, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x00000026,
    0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x00000026, 0x00000003,
    0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00070005, 0x00000029, 0x4d5f6c67, 0x56687365,
    0x69747265, 0x45736563, 0x00005458, 0x00030005, 0x00000033, 0x00000050, 0x00040006, 0x00000033,
    0x00000000, 0x00000076, 0x00030005, 0x00000035, 0x00000070, 0x000a0005, 0x00000044, 0x505f6c67,
    0x696d6972, 0x65766974, 0x61697254, 0x656c676e, 0x69646e49, 0x45736563, 0x00005458, 0x00030047,
    0x00000026, 0x00000002, 0x00050048, 0x00000026, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x00000026, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000026, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x00000026, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000032,
    0x00000006, 0x00000004, 0x00030047, 0x00000033, 0x00000002, 0x00050048, 0x00000033, 0x00000000,
    0x00000023, 0x00000000, 0x00040047, 0x00000044, 0x0000000b, 0x000014b0, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x0004002b,
    0x00000006, 0x00000007, 0x00000001, 0x0004002b, 0x00000006, 0x00000008, 0x00000003, 0x00040015,
    0x00000009, 0x00000020, 0x00000001, 0x00040020, 0x0000000a, 0x00000007, 0x00000009, 0x0004002b,
    0x00000009, 0x0000000c, 0x00000000, 0x0004002b, 0x00000009, 0x00000013, 0x00000003, 0x00020014,
    0x00000014, 0x00030016, 0x00000016, 0x00000020, 0x00040017, 0x00000017, 0x00000016, 0x00000002,
    0x00040020, 0x00000018, 0x00000007, 0x00000017, 0x0004002b, 0x00000009, 0x0000001b, 0x00000001,
    0x0004002b, 0x00000009, 0x0000001d, 0x00000002, 0x00040017, 0x00000024, 0x00000016, 0x00000004,
    0x0004001c, 0x00000025, 0x00000016, 0x00000007, 0x0006001e, 0x00000026, 0x00000024, 0x00000016,
    0x00000025, 0x00000025, 0x0004001c, 0x00000027, 0x00000026, 0x00000008, 0x00040020, 0x00000028,
    0x00000003, 0x00000027, 0x0004003b, 0x00000028, 0x00000029, 0x00000003, 0x0004002b, 0x00000016,
    0x0000002c, 0x40000000, 0x0004002b, 0x00000016, 0x0000002e, 0x3f800000, 0x0004002b, 0x00000006,
    0x00000031, 0x00000002, 0x0004001c, 0x00000032, 0x00000006, 0x00000031, 0x0003001e, 0x00000033,
    0x00000032, 0x00040020, 0x00000034, 0x00000009, 0x00000033, 0x0004003b, 0x00000034, 0x00000035,
    0x00000009, 0x00040020, 0x00000036, 0x00000009, 0x00000006, 0x00040020, 0x0000003d, 0x00000003,
    0x00000024, 0x00040017, 0x00000041, 0x00000006, 0x00000003, 0x0004001c, 0x00000042, 0x00000041,
    0x00000007, 0x00040020, 0x00000043, 0x00000003, 0x00000042, 0x0004003b, 0x00000043, 0x00000044,
    0x00000003, 0x0004002b, 0x00000006, 0x00000045, 0x00000000, 0x0006002c, 0x00000041, 0x00000046,
    0x00000045, 0x00000007, 0x00000031, 0x00040020, 0x00000047, 0x00000003, 0x00000041, 0x0006002c,
    0x00000041, 0x00000049, 0x00000007, 0x00000007, 0x00000007, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000007,
    0x0004003b, 0x00000018, 0x00000019, 0x00000007, 0x000314af, 0x00000008, 0x00000007, 0x0003003e,
    0x0000000b, 0x0000000c, 0x000200f9, 0x0000000d, 0x000200f8, 0x0000000d, 0x000400f6, 0x0000000f,
    0x00000010, 0x00000000, 0x000200f9, 0x00000011, 0x000200f8, 0x00000011, 0x0004003d, 0x00000009,
    0x00000012, 0x0000000b, 0x000500b1, 0x00000014, 0x00000015, 0x00000012, 0x00000013, 0x000400fa,
    0x00000015, 0x0000000e, 0x0000000f, 0x000200f8, 0x0000000e, 0x0004003d, 0x00000009, 0x0000001a,
    0x0000000b, 0x000500c4, 0x00000009, 0x0000001c, 0x0000001a, 0x0000001b, 0x000500c7, 0x00000009,
    0x0000001e, 0x0000001c, 0x0000001d, 0x0004006f, 0x00000016, 0x0000001f, 0x0000001e, 0x0004003d,
    0x00000009, 0x00000020, 0x0000000b, 0x000500c7, 0x00000009, 0x00000021, 0x00000020, 0x0000001d,
    0x0004006f, 0x00000016, 0x00000022, 0x00000021, 0x00050050, 0x00000017, 0x00000023, 0x0000001f,
    0x00000022, 0x0003003e, 0x00000019, 0x00000023, 0x0004003d, 0x00000009, 0x0000002a, 0x0000000b,
    0x0004003d, 0x00000017, 0x0000002b, 0x00000019, 0x0005008e, 0x00000017, 0x0000002d, 0x0000002b,
    0x0000002c, 0x00050050, 0x00000017, 0x0000002f, 0x0000002e, 0x0000002e, 0x00050083, 0x00000017,
    0x00000030, 0x0000002d, 0x0000002f, 0x00060041, 0x00000036, 0x00000037, 0x00000035, 0x0000000c,
    0x0000000c, 0x0004003d, 0x00000006, 0x00000038, 0x00000037, 0x0004007c, 0x00000016, 0x00000039,
    0x00000038, 0x00050051, 0x00000016, 0x0000003a, 0x00000030, 0x00000000, 0x00050051, 0x00000016,
    0x0000003b, 0x00000030, 0x00000001, 0x00070050, 0x00000024, 0x0000003c, 0x0000003a, 0x0000003b,
    0x00000039, 0x0000002e, 0x00060041, 0x0000003d, 0x0000003e, 0x00000029, 0x0000002a, 0x0000000c,
    0x0003003e, 0x0000003e, 0x0000003c, 0x000200f9, 0x00000010, 0x000200f8, 0x00000010, 0x0004003d,
    0x00000009, 0x0000003f, 0x0000000b, 0x00050080, 0x00000009, 0x00000040, 0x0000003f, 0x0000001b,
    0x0003003e, 0x0000000b, 0x00000040, 0x000200f9, 0x0000000d, 0x000200f8, 0x0000000f, 0x00050041,
    0x00000047, 0x00000048, 0x00000044, 0x0000000c, 0x0003003e, 0x00000048, 0x00000046, 0x000100fd,
    0x00010038,
];
