//! Pipelines as the title makes them, trimmed and not, drawn on the card.

use std::time::Duration;

use victory_shader::emit::{HostShader, UserData};
use victory_shader::{HwStage, RootType};
use victory_vk::shader::pipeline::Pipeline;

use super::fixtures::{MESH, PIXEL_A, PIXEL_B};
use super::*;
use crate::object::{S_OK, This, slot};
use crate::pipeline::{PIPELINE_IIDS, StreamDesc, create_stream, prime_translation, vk_of};
use crate::test_card::{backend, in_vk, vvl_clean};

#[test]
fn the_switch() {
    assert_eq!(which_of(None), Which::NoPixels);
    assert_eq!(which_of(Some("1")), Which::NoPixels);
    assert_eq!(which_of(Some(" 0 ")), Which::None);
    assert_eq!(which_of(Some("all")), Which::All);
}

#[test]
fn a_trimmed_program_has_a_name_of_its_own() {
    let (a, b) = ([1; 32], [2; 32]);
    let all = [
        name(&a, &[1, 2]),
        name(&a, &[1, 3]),
        name(&b, &[1, 2]),
        a,
        b,
    ];
    for (i, x) in all.iter().enumerate() {
        assert!(all[..i].iter().all(|y| x != y));
    }
    assert_eq!(all[0], name(&a, &[1, 2]));
}

/// The words of user data [`MESH`] reads.
const USER_WORDS: u32 = 4;
const SIDE: u32 = 512;
const COLOR: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
const DEPTH: vk::Format = vk::Format::D32_SFLOAT;
/// The same two as the title names them.
const TITLE_COLOR: u32 = 2;
const TITLE_DEPTH: u32 = 40;

/// Primes the shader cache and the translation cache with `spirv` as what
/// `container` translates to.
fn prime(b: &Backend, stage: Stage, container: &[u8], spirv: &[u32], base: u32) {
    let (name, hw, words) = match stage {
        Stage::Mesh => ("mesh", HwStage::Ms, USER_WORDS),
        _ => ("pixel", HwStage::Ps, 0),
    };
    // (nothing reads it: it keys the translation)
    let dxil = [b"mesh trim test: ", container].concat();
    let mut root = RootLayout::for_title(&[], &[], &[], words, true);
    root.push_base = base;
    let rev = match stage {
        Stage::Mesh if victory_vk::shader::mesh_hoist::enabled() => mesh_revision(),
        _ => revision(),
    };
    let key = Key::new(&dxil, stage, &root, &Target::default(), rev);
    let spirv = Spirv {
        words: spirv.to_vec(),
        wave_size: 0,
    };
    b.cache.put(&key, &spirv).expect("cached");
    let host = HostShader {
        stage: hw,
        dxil,
        user_data: (0..words)
            .map(|index| UserData {
                index,
                slot: 0,
                root: RootType::Constants,
                dword: index,
            })
            .collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    };
    let translated = Translated {
        host,
        used: Vec::new(),
        stores: true,
    };
    prime_translation(name, container, translated);
}

/// A pipeline of the title's of these containers: its stream has depth
/// writes, tested for less, and a target if it has a pixel program.
fn pso(mesh: &[u8], pixel: Option<&[u8]>) -> This {
    let words = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let code = |c: &[u8]| {
        [
            (c.as_ptr() as u64).to_le_bytes(),
            (c.len() as u64).to_le_bytes(),
        ]
    };
    let mut depth = words(&[1, 1, 2, 0]);
    depth.resize(56, 0);
    let mut targets = [0; 9];
    if pixel.is_some() {
        (targets[0], targets[8]) = (TITLE_COLOR, 1);
    }
    let mut subs = vec![
        (24, 8, code(mesh).concat()),
        (10, 4, words(&[3, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0])),
        (21, 4, depth),
        (14, 4, words(&[3])),
        (15, 4, words(&targets)),
        (16, 4, words(&[TITLE_DEPTH])),
        (17, 4, words(&[1, 0])),
    ];
    if let Some(p) = pixel {
        subs.push((2, 8, code(p).concat()));
    }
    let mut stream = Vec::new();
    for (kind, at, data) in subs {
        let (len, _) = crate::pipeline::subobject(kind).expect("a sized subobject");
        let mut s = vec![0; len];
        s[..4].copy_from_slice(&kind.to_le_bytes());
        s[at..at + data.len()].copy_from_slice(&data);
        stream.extend(s);
    }
    let desc = StreamDesc {
        size: stream.len(),
        stream: stream.as_ptr(),
    };
    let mut p: This = std::ptr::null();
    let made = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
    assert_eq!(made, S_OK);
    p
}

/// The pipeline of `p`'s shaders and state, made with this trim.
fn made(p: This, trim: Which) -> VkPso {
    let (g, state) = vk_of(p).expect("a vk PSO").drawable().unwrap();
    let b = backend();
    VkPso {
        b,
        kind: Kind::Graphics(Box::new(
            graphics_stages(b, &g.shaders, Some(state.clone()), trim).unwrap(),
        )),
        dispatched: Default::default(),
    }
}

/// The pipeline a draw with `pso` gets once its optimised link is there.
fn optimised(pso: &VkPso, pixel: bool) -> (Ticket, Pipeline) {
    let colors: &[u32] = if pixel { &[TITLE_COLOR] } else { &[] };
    let t = graphics(pso, colors, TITLE_DEPTH, 1, false).expect("a ticket");
    let began = Instant::now();
    loop {
        if let Some(made) = pso.b.compile.get(t) {
            let made = made.expect("a pipeline");
            if made.optimised {
                return (t, made);
            }
        }
        assert!(began.elapsed() < Duration::from_secs(60), "no pipeline");
        std::thread::sleep(Duration::from_millis(2));
    }
}

struct Image {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    range: vk::ImageSubresourceRange,
}

/// The targets, a buffer to read them from and the card's clock.
struct Rig {
    b: &'static Backend,
    color: Image,
    depth: Image,
    back: victory_vk::device::Buf,
    clock: vk::QueryPool,
    mesh: ash::ext::mesh_shader::Device,
}

/// One draw: its groups, and the program's user data.
#[derive(Clone, Copy)]
struct Draw {
    groups: u32,
    push: [u32; 4],
}

impl Rig {
    fn new(b: &'static Backend) -> Rig {
        let dev = &b.dev;
        let d = &dev.device;
        let image = |format, usage, aspect_mask| {
            let extent = vk::Extent3D {
                width: SIDE,
                height: SIDE,
                depth: 1,
            };
            let ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(extent)
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC);
            let range = vk::ImageSubresourceRange {
                aspect_mask,
                level_count: 1,
                layer_count: 1,
                ..Default::default()
            };
            // SAFETY: valid create infos; the image has memory of its own, for as long as the
            // process.
            unsafe {
                let image = d.create_image(&ci, None).unwrap();
                let req = d.get_image_memory_requirements(image);
                let ty = dev
                    .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                    .unwrap();
                let ai = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty);
                let memory = d.allocate_memory(&ai, None).unwrap();
                d.bind_image_memory(image, memory, 0).unwrap();
                let vi = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(range);
                let view = d.create_image_view(&vi, None).unwrap();
                Image {
                    image,
                    memory,
                    view,
                    range,
                }
            }
        };
        let color = image(
            COLOR,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
            vk::ImageAspectFlags::COLOR,
        );
        let depth = image(
            DEPTH,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
        );
        let back = dev
            .buffer(
                u64::from(SIDE * SIDE) * 20,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .unwrap();
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        // SAFETY: a valid create info.
        let clock = unsafe { d.create_query_pool(&ci, None) }.unwrap();
        Rig {
            b,
            color,
            depth,
            back,
            clock,
            mesh: ash::ext::mesh_shader::Device::new(&dev.instance, d),
        }
    }

    /// Draws with `p` into cleared targets: the picture, the depths and the
    /// draw's nanoseconds on the card.
    fn draw(&self, p: &Pipeline, pixel: bool, draw: Draw) -> (Vec<u32>, f64) {
        let dev = &self.b.dev;
        let d = &dev.device;
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: SIDE,
                height: SIDE,
            },
        };
        let viewport = vk::Viewport {
            width: SIDE as f32,
            height: SIDE as f32,
            max_depth: 1.0,
            ..Default::default()
        };
        let clear = |i: &Image, value| {
            vk::RenderingAttachmentInfo::default()
                .image_view(i.view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(value)
        };
        let far = vk::ClearDepthStencilValue {
            depth: 1.0,
            stencil: 0,
        };
        let colors = [clear(&self.color, vk::ClearValue::default())];
        let depth = clear(&self.depth, vk::ClearValue { depth_stencil: far });
        let info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(if pixel { &colors } else { &[] })
            .depth_attachment(&depth);
        let general = [&self.color, &self.depth].map(|i| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(all)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(all)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(i.image)
                .subresource_range(i.range)
        });
        let mut push = vec![0; p.push_bytes as usize];
        let at = p.push[Stage::Mesh as usize].base as usize;
        for (to, w) in push[at..].chunks_exact_mut(4).zip(draw.push) {
            to.copy_from_slice(&w.to_le_bytes());
        }
        dev.once(|cb| {
            // SAFETY: recording; every object outlives the submission, which `once` waits for.
            unsafe {
                d.cmd_reset_query_pool(cb, self.clock, 0, 2);
                let dep = vk::DependencyInfo::default().image_memory_barriers(&general);
                d.cmd_pipeline_barrier2(cb, &dep);
                d.cmd_begin_rendering(cb, &info);
                d.cmd_bind_pipeline(cb, p.bind_point, p.pipeline);
                d.cmd_set_viewport_with_count(cb, &[viewport]);
                d.cmd_set_scissor_with_count(cb, &[area]);
                d.cmd_set_blend_constants(cb, &[0.0; 4]);
                d.cmd_set_stencil_reference(cb, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
                d.cmd_set_depth_bounds(cb, 0.0, 1.0);
                d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::ALL, 0, &push);
                d.cmd_write_timestamp2(cb, all, self.clock, 0);
                self.mesh.cmd_draw_mesh_tasks(cb, draw.groups, 1, 1);
                d.cmd_write_timestamp2(cb, all, self.clock, 1);
                d.cmd_end_rendering(cb);
            }
            dev.barrier(cb);
            let pixels = u64::from(SIDE * SIDE);
            for (i, at) in [(&self.color, 0), (&self.depth, pixels * 16)] {
                let layers = vk::ImageSubresourceLayers::default()
                    .aspect_mask(i.range.aspect_mask)
                    .layer_count(1);
                let copy = [vk::BufferImageCopy::default()
                    .buffer_offset(at)
                    .image_subresource(layers)
                    .image_extent(area.extent.into())];
                let layout = vk::ImageLayout::GENERAL;
                // SAFETY: as above.
                unsafe { d.cmd_copy_image_to_buffer(cb, i.image, layout, self.back.buffer, &copy) };
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let mut t = [0u64; 2];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: the submission that wrote both is done.
        unsafe { d.get_query_pool_results(self.clock, 0, &mut t, flags) }.unwrap();
        let period = f64::from(dev.props.limits.timestamp_period);
        let from = if pixel { 0 } else { (SIDE * SIDE * 4) as usize };
        let seen = self.back.words()[from..(SIDE * SIDE * 5) as usize].to_vec();
        (seen, (t[1] - t[0]) as f64 * period)
    }

    fn free(self) {
        let d = &self.b.dev.device;
        // SAFETY: idle (every draw waited); ours.
        unsafe {
            for i in [&self.color, &self.depth] {
                d.destroy_image_view(i.view, None);
                d.destroy_image(i.image, None);
                d.free_memory(i.memory, None);
            }
            d.destroy_query_pool(self.clock, None);
        }
        self.b.dev.free(&self.back);
    }
}

/// Triangles all over the targets, behind and through each other, clipped and
/// culled.
const PICTURE: Draw = Draw {
    groups: 40,
    push: [42, 40, 40, 0],
};
/// Meshlets off the screen: what the mesh stage costs alone.
const MANY: Draw = Draw {
    groups: 16_384,
    push: [42, 40, 40, 1],
};

fn close(p: This) {
    assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
}

/// The mesh stage of `pso`: its name and how many words it has.
fn mesh_stage(pso: &VkPso) -> ([u8; 32], usize) {
    let s = &pso.stages()[0];
    assert_eq!(s.stage, Stage::Mesh);
    (s.hash, s.spirv.get().unwrap().words.len())
}

/// The picture both pipelines draw, bit for bit; then, by turns, how long the
/// card takes for a meshlet of each off the screen (`what` names them).
fn same_picture(rig: &Rig, what: &str, whole: &VkPso, trimmed: &VkPso, pixel: bool) -> Vec<u32> {
    assert_eq!(mesh_stage(whole).1, MESH.len(), "as it is translated");
    assert!(mesh_stage(trimmed).1 < MESH.len(), "trimmed");
    let ((t, a), (u, b)) = (optimised(whole, pixel), optimised(trimmed, pixel));
    assert_ne!(t, u, "a trimmed stage makes another pipeline");
    let (want, got) = (
        rig.draw(&a, pixel, PICTURE).0,
        rig.draw(&b, pixel, PICTURE).0,
    );
    let drawn = want.iter().filter(|&&w| w != 0 && w != 1f32.to_bits());
    assert!(drawn.count() > 10_000, "a picture to compare");
    let differ = want.iter().zip(&got).filter(|(a, b)| a != b).count();
    assert_eq!(differ, 0, "words of the picture that differ");

    let mut best = [f64::MAX; 2];
    for _ in 0..12 {
        for (best, p) in best.iter_mut().zip([&a, &b]) {
            *best = best.min(rig.draw(p, pixel, MANY).1 / f64::from(MANY.groups));
        }
    }
    eprintln!(
        "{what}: {:.2} ns a meshlet, trimmed {:.2}",
        best[0], best[1]
    );
    want
}

/// A depth pass: by default its mesh stage hands on nothing but built-ins,
/// and draws the same depths.
#[test]
fn gpu_vk_a_mesh_pipeline_without_pixels_draws_the_same_trimmed() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let mesh = b"mesh trim test container: mesh".to_vec();
    prime(b, Stage::Mesh, &mesh, MESH, 0);
    let p = pso(&mesh, None);
    let own = vk_of(p).unwrap();
    assert!(own.refused().is_none(), "{:?}", own.refused());
    let (whole, trimmed) = (made(p, Which::None), made(p, Which::NoPixels));
    assert_eq!(mesh_stage(own), mesh_stage(&trimmed), "the default");
    assert_ne!(mesh_stage(own).0, mesh_stage(&whole).0);
    let rig = Rig::new(b);
    same_picture(&rig, "no pixel program", &whole, own, false);
    rig.free();
    vvl_clean();
    close(p);
}

/// Two pixel programs that read different outputs of one mesh program: each
/// pair draws what it drew, and no stage or pipeline is taken for another's.
#[test]
fn gpu_vk_two_pixel_programs_behind_one_mesh_program_draw_the_same_trimmed() {
    if !in_vk() {
        return;
    }
    let b = backend();
    let mesh = b"mesh trim test container: mesh".to_vec();
    prime(b, Stage::Mesh, &mesh, MESH, 0);
    let rig = Rig::new(b);
    let mut seen = Vec::new();
    for (container, words) in [
        (b"mesh trim test container: a".to_vec(), PIXEL_A),
        (b"mesh trim test container: b".to_vec(), PIXEL_B),
    ] {
        prime(b, Stage::Pixel, &container, words, 16);
        let p = pso(&mesh, Some(&container));
        let own = vk_of(p).unwrap();
        assert!(own.refused().is_none(), "{:?}", own.refused());
        assert_eq!(mesh_stage(own).1, MESH.len(), "by default as it is");
        let trimmed = made(p, Which::All);
        let picture = same_picture(&rig, "a pixel program", own, &trimmed, true);
        seen.push((mesh_stage(&trimmed).0, optimised(&trimmed, true).0, picture));
        close(p);
    }
    let [a, b] = &seen[..] else { unreachable!() };
    assert_ne!(a.0, b.0, "each has a mesh stage of its own");
    assert_ne!(a.1, b.1, "and a pipeline");
    assert!(a.2 != b.2, "and a picture");
    rig.free();
    vvl_clean();
}
