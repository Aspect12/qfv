//! Mesh pipelines among vertex ones: both draw the same triangle, so a list
//! of both leaves the colours that vertex pipelines alone do. A mesh pipeline
//! that declared a dynamic topology lost its depth bias on NVIDIA's driver
//! (`shader::pipeline::dynamic_states`).

use std::time::Duration;

use super::*;

/// The triangle with `key` from the world's pool, by a mesh program or a
/// vertex one: its last form (a fast link comes first).
fn tri_of(w: &World, key: &GraphicsKey, mesh: bool) -> Pipeline {
    let program = |stage, words: &[u32], user, base| {
        let spirv = Spirv {
            words: words.to_vec(),
            wave_size: 0,
        };
        let root = RootLayout {
            user_data_words: user,
            push_base: base,
            ..Default::default()
        };
        (stage, Arc::new(spirv), root)
    };
    let mut key = key.clone();
    let first = if mesh {
        key.stages[0] = (Stage::Mesh, [3; 32]);
        program(Stage::Mesh, TRI_MESH, 2, 0)
    } else {
        program(Stage::Vertex, TRI_VERT, 2, 0)
    };
    let programs = vec![first, program(Stage::Pixel, TRI_FRAG, 4, 16)];
    let t = w.pool.graphics(&key, programs);
    loop {
        let p = w.pool.wait(t).unwrap();
        if p.optimised {
            return p;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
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

const DEPTH: vk::Format = vk::Format::D32_SFLOAT;

/// `key()` with a depth target, its culling, bias and depth test by `seed`.
fn some_key(seed: u64) -> GraphicsKey {
    let mut n = numbers(seed);
    let mut k = key();
    k.depth_format = DEPTH;
    let r = &mut k.raster;
    r.cull = vk::CullModeFlags::from_raw([0, 0, 1, 2][n(4) as usize]);
    r.front_ccw = n(2) == 0;
    if n(3) == 0 {
        let constant = [-3_000_000.0f32, 1000.0, 3_000_000.0][n(3) as usize];
        let clamp = [0.0f32, 0.01, -0.01][n(3) as usize];
        r.depth_bias = Some((constant.to_bits(), clamp.to_bits(), 1.0f32.to_bits()));
    }
    let d = &mut k.depth_stencil;
    if n(4) != 0 {
        d.depth_test = true;
        d.depth_write = n(3) != 0;
        d.depth_compare = vk::CompareOp::from_raw(n(8) as i32);
    }
    k.strip_cut = n(2) == 0;
    k
}

/// A depth target of the world's size, with its memory.
fn depth_target(dev: &Device) -> (DepthTarget, vk::DeviceMemory) {
    let d = &dev.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(DEPTH)
        .extent(vk::Extent3D {
            width: W,
            height: H,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST);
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
            .aspect_mask(vk::ImageAspectFlags::DEPTH)
            .level_count(1)
            .layer_count(1);
        let ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(DEPTH)
            .subresource_range(range);
        (image, mem, d.create_image_view(&ci, None).unwrap())
    };
    let prelude = crate::sync::Prelude::default();
    prelude.add_image(image, vk::ImageAspectFlags::DEPTH, true);
    dev.once(|cb| prelude.record(d, cb)).unwrap();
    let t = DepthTarget {
        view,
        image,
        format: DEPTH,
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

/// The list of `seed` with `pipes`: cleared targets, then draws in different
/// parts of them at different depths. Returns the colour targets' texels.
fn list(
    (w, dev): (&World, &Device),
    depth: &DepthTarget,
    pipes: &[Pipeline],
    seed: u64,
) -> [Vec<u32>; 2] {
    let mut n = numbers(seed);
    let mut r = w.recorder(dev);
    for c in &w.colors {
        r.clear_color(c, [0.0; 4], &[]);
    }
    r.clear_depth(depth, Some(0.5), None, &[]);
    r.full_barrier();
    setup(&mut r, w, 0);
    r.set_targets(&w.colors, Some(*depth));
    for i in 0..24 {
        let p = &pipes[n(pipes.len() as u32) as usize];
        r.set_pipeline(p);
        let z = [0.3f32, 0.5, 0.501, 0.7][n(4) as usize].to_bits();
        r.set_user_data(Bind::Graphics, Stage::Pixel, 0, &[i * 9 + 1, i, 7, i + 1]);
        r.set_scissors(&[half(n(5) as i32)]);
        r.set_topology(
            [
                vk::PrimitiveTopology::TRIANGLE_LIST,
                vk::PrimitiveTopology::TRIANGLE_STRIP,
            ][n(2) as usize],
        );
        if p.push[Stage::Mesh as usize].user_words != 0 {
            r.set_user_data(Bind::Graphics, Stage::Mesh, 0, &[z]);
            r.dispatch_mesh(1, 1, 1);
        } else {
            r.set_user_data(Bind::Graphics, Stage::Vertex, 0, &[z]);
            r.draw(3, 1, 0, 0);
        }
        if n(8) == 0 {
            r.full_barrier();
        }
    }
    w.run(dev, r.finish().unwrap());
    w.pixels(dev)
}

#[test]
fn vk_gpu_mesh_pipelines_among_vertex_ones_keep_their_state() {
    let Some(k) = Kit::for_test() else { return };
    let dev = &k.dev;
    if dev.feats.mesh.mesh_shader != vk::TRUE {
        return;
    }
    let _ = k.vvl_check();
    let w = world(dev, "mesh-state");
    let (depth, mem) = depth_target(dev);
    let keys: Vec<_> = (1..60).map(some_key).collect();
    let [vertex, mesh] =
        [false, true].map(|mesh| keys.iter().map(|k| tri_of(&w, k, mesh)).collect::<Vec<_>>());
    // The same keys at the same places, half of them by a mesh program.
    let (want, mixed) = (vertex.repeat(2), [mesh, vertex].concat());
    let mut seen = std::collections::HashSet::new();
    let mut wrong = Vec::new();
    for seed in 1..120 {
        let picture = list((&w, dev), &depth, &want, seed);
        if list((&w, dev), &depth, &mixed, seed) != picture {
            wrong.push(seed);
        }
        seen.insert(picture);
    }
    assert!(wrong.is_empty(), "lists drawn wrong: {wrong:?}");
    assert!(seen.len() > 90, "the lists differ");
    // SAFETY: idle; ours.
    unsafe {
        dev.device.destroy_image_view(depth.view, None);
        dev.device.destroy_image(depth.image, None);
        dev.device.free_memory(mem, None);
    }
    w.end(dev);
    k.vvl_check().unwrap();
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
