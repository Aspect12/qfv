//! The pass's programs on the card, before and after it: the same words, the
//! time each takes, and the way a stage gets there from the title's side.

use victory_shader::emit::{HostShader, UserData};
use victory_shader::{HwStage, RootType};
use victory_vk::device::Buf;
use victory_vk::shader::layout::RootViewKind;

use super::fixtures::*;
use super::spirv::coalesce;
use super::*;
use crate::object::{S_OK, This, slot};
use crate::pipeline::{
    Bytecode, ComputeHead, PIPELINE_IIDS, Translated, create_compute, prime_translation, vk_of,
};
use crate::test_card::{backend, in_vk, in_vk_with, vvl_clean};

/// Threads of the timed dispatch, and rows of the source.
const THREADS: u32 = 1024 * 256;
const ROWS: u32 = 4096;
/// Words past the exact tests' rooms that nothing may write.
const DST_WORDS: usize = 512;

/// The root layout of every program here.
fn root() -> RootLayout {
    let mut root = RootLayout::for_title(&[], &[0], &[1], 4, true);
    root.use_bda_rooms(1);
    assert_eq!(
        root.root_views,
        [(0, RootViewKind::Srv), (1, RootViewKind::Uav)]
    );
    assert_eq!((root.rooms_at(), root.sink_at()), (32, Some(40)));
    root
}

struct Run {
    /// The words of room pushed for the source (none: a null view) and for
    /// the destination.
    src: Option<u32>,
    dst: u32,
    ud: [u32; 4],
    groups: u32,
}

struct Rig {
    b: &'static Backend,
    layout: vk::PipelineLayout,
    clock: vk::QueryPool,
    src: Buf,
    dst: Buf,
    sink: Buf,
    fresh: Buf,
    back: Buf,
    /// What `src` holds.
    words: Vec<u32>,
}

impl Rig {
    fn new(b: &'static Backend) -> Rig {
        let dev = &b.dev;
        let d = &dev.device;
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::ALL)
            .size(root().push_bytes())];
        let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
        // SAFETY: a valid create info.
        let layout = unsafe { d.create_pipeline_layout(&info, None) }.unwrap();
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        // SAFETY: as above.
        let clock = unsafe { d.create_query_pool(&info, None) }.unwrap();
        let near = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let (up, down) = (
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::BufferUsageFlags::TRANSFER_DST,
        );
        let buffer = |words: u32, usage, props| {
            let bytes = u64::from(words) * 4;
            dev.buffer(bytes, usage, props).unwrap()
        };
        let words: Vec<u32> = (0..ROWS * 4)
            .map(|i| 0x9E37_79B1u32.wrapping_mul(i + 1))
            .collect();
        let rig = Rig {
            b,
            layout,
            clock,
            src: buffer(ROWS * 4, storage, near),
            dst: buffer(THREADS, storage, near),
            sink: buffer(16, storage, near),
            fresh: buffer(ROWS * 4, up, host),
            back: buffer(THREADS + 16, down, host),
            words,
        };
        let fresh = rig.fresh.words();
        fresh[..rig.words.len()].copy_from_slice(&rig.words);
        dev.once(|cb| {
            let all = [vk::BufferCopy::default().size(u64::from(ROWS) * 16)];
            // SAFETY: recording; both buffers are that long.
            unsafe { d.cmd_copy_buffer(cb, rig.fresh.buffer, rig.src.buffer, &all) };
            dev.barrier(cb);
        })
        .unwrap();
        // From here on: what `dst` starts as.
        for (i, w) in fresh.iter_mut().enumerate() {
            *w = 0xD000_0000 | i as u32;
        }
        rig
    }

    fn pipeline(&self, words: &[u32]) -> vk::Pipeline {
        let d = &self.b.dev.device;
        let info = vk::ShaderModuleCreateInfo::default().code(words);
        // SAFETY: SPIR-V the validation layer looks at, a layout of its push block.
        unsafe {
            let module = d.create_shader_module(&info, None).unwrap();
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(module)
                        .name(c"main"),
                )
                .layout(self.layout)];
            let made = d.create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            d.destroy_shader_module(module, None);
            made.unwrap()[0]
        }
    }

    /// The destination's first `keep` words after `run`, the sink's, and the
    /// dispatch's milliseconds on the card.
    fn run(
        &self,
        (pipeline, layout): (vk::Pipeline, vk::PipelineLayout),
        run: &Run,
        keep: usize,
    ) -> (Vec<u32>, Vec<u32>, f64) {
        let dev = &self.b.dev;
        let d = &dev.device;
        let mut push = Vec::new();
        for a in [run.src.map_or(0, |_| self.src.address), self.dst.address] {
            push.extend([a as u32, (a >> 32) as u32]);
        }
        push.extend(run.ud);
        push.extend([run.src.unwrap_or(0), run.dst]);
        push.extend([self.sink.address as u32, (self.sink.address >> 32) as u32]);
        let push: Vec<u8> = push.iter().flat_map(|w| w.to_le_bytes()).collect();
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        let bytes = |words: usize| [vk::BufferCopy::default().size(words as u64 * 4)];
        dev.once(|cb| {
            // SAFETY: recording; every object outlives the submission, which `once` waits for.
            unsafe {
                d.cmd_reset_query_pool(cb, self.clock, 0, 2);
                d.cmd_copy_buffer(cb, self.fresh.buffer, self.dst.buffer, &bytes(DST_WORDS));
                d.cmd_fill_buffer(cb, self.sink.buffer, 0, 64, 0x5151_5151);
                dev.barrier(cb);
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, &push);
                d.cmd_write_timestamp2(cb, all, self.clock, 0);
                d.cmd_dispatch(cb, run.groups, 1, 1);
                d.cmd_write_timestamp2(cb, all, self.clock, 1);
                dev.barrier(cb);
                d.cmd_copy_buffer(cb, self.dst.buffer, self.back.buffer, &bytes(keep));
                let sink = [bytes(16)[0].dst_offset(keep as u64 * 4)];
                d.cmd_copy_buffer(cb, self.sink.buffer, self.back.buffer, &sink);
            }
            dev.host_read_barrier(cb);
        })
        .unwrap();
        let mut t = [0u64; 2];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
        // SAFETY: the submission that wrote both is done.
        unsafe { d.get_query_pool_results(self.clock, 0, &mut t, flags) }.unwrap();
        let ns = (t[1] - t[0]) as f64 * f64::from(dev.props.limits.timestamp_period);
        let back = self.back.words();
        let (dst, sink) = (back[..keep].to_vec(), back[keep..keep + 16].to_vec());
        (dst, sink, ns / 1e6)
    }

    /// Both forms of `program`.
    fn both(&self, program: &str) -> [vk::Pipeline; 2] {
        let before = words(program);
        let (after, _) = coalesce(&before).expect("a group");
        [self.pipeline(&before), self.pipeline(&after)]
    }

    fn free(self, pipelines: impl IntoIterator<Item = vk::Pipeline>) {
        let d = &self.b.dev.device;
        // SAFETY: idle (every run waited); ours.
        unsafe {
            for p in pipelines {
                d.destroy_pipeline(p, None);
            }
            d.destroy_query_pool(self.clock, None);
            d.destroy_pipeline_layout(self.layout, None);
        }
        for b in [&self.src, &self.dst, &self.sink, &self.fresh, &self.back] {
            self.b.dev.free(b);
        }
    }
}

/// Rows inside, across and past the end of a view, of a null view, and at
/// byte offsets near 2^32: both forms store the same, by the rule, and
/// nothing past a room or past the sink's first word.
#[test]
fn gpu_vk_grouped_loads_read_what_single_ones_do() {
    if !in_vk() {
        return;
    }
    let rig = Rig::new(backend());
    let programs: [(&str, &[u32]); 7] = [
        (PROBE_2, &[0, 1]),
        (PROBE_3, &[0, 1, 2]),
        (PROBE_4, &[0, 1, 2, 3]),
        (PROBE_4_RAW, &[0, 1, 2, 3]),
        (PROBE_GAP, &[0, 2, 3]),
        (CONSTS, &[]),
        (AGAIN, &[]),
    ];
    let offsets = [0u32, 20, 0x8000_0000, 0xffff_ff80, 0xffff_fff0, 0xffff_fffc];
    let rooms = [
        None,
        Some(0),
        Some(1),
        Some(3),
        Some(4),
        Some(6),
        Some(63),
        Some(65),
        Some(4096),
    ];
    let (mut used, mut across) = (Vec::new(), 0);
    for (n, (program, elements)) in programs.into_iter().enumerate() {
        let both = rig.both(program);
        for off in offsets {
            for room in rooms {
                let run = Run {
                    src: room,
                    // (the program that reads what it writes: cut that view)
                    dst: if program == AGAIN {
                        room.unwrap_or(0).min(256)
                    } else {
                        256
                    },
                    ud: [off, 0, 0, 0],
                    groups: 1,
                };
                let [a, b] = both.map(|p| rig.run((p, rig.layout), &run, DST_WORDS));
                let what = format!("program {n}, offset {off:#x}, room {room:?}");
                assert!(a.0 == b.0, "{what}");
                assert_eq!(a.1[1..], b.1[1..], "{what}: past the sink's word");
                let past = (256..DST_WORDS as u32).map(|i| 0xD000_0000 | i);
                assert!(b.0[256..].iter().copied().eq(past), "{what}: past the room");
                for t in 0..64u32 {
                    let mut zeros = 0;
                    for (j, e) in elements.iter().enumerate() {
                        let i = (off.wrapping_add(4 * t) >> 2) + e;
                        let inside = i < room.unwrap_or(0);
                        let want = if inside { rig.words[i as usize] } else { 0 };
                        assert_eq!(b.0[4 * t as usize + j], want, "{what}, thread {t}");
                        zeros += usize::from(!inside);
                    }
                    across += usize::from(zeros != 0 && zeros != elements.len());
                }
            }
        }
        used.extend(both);
    }
    assert!(across > 100, "{across} rows lay across an end");
    rig.free(used);
    vvl_clean();
}

/// Every thread folds 512 rows of two, three and four words: the same sums,
/// and how long both forms take (told, not judged: the card is shared).
#[test]
fn gpu_vk_grouped_loads_fold_to_the_same_sums() {
    if !in_vk() {
        return;
    }
    let rig = Rig::new(backend());
    let mut used = Vec::new();
    for (program, k) in [(FOLD_2, 2), (FOLD_3, 3), (FOLD_4, 4)] {
        let both = rig.both(program);
        // Rows one a group of threads, one a thread; half of the rows past
        // the room (its end inside a row); all of them.
        let whole = ROWS * k;
        for (what, mix, room) in [
            ("one row", 0, whole),
            ("a row a thread", ROWS - 1, whole),
            ("half past the room", ROWS - 1, whole / 2 + 1),
            ("all past the room", ROWS - 1, 0),
        ] {
            let run = Run {
                src: Some(room),
                dst: THREADS,
                ud: [512, ROWS - 1, 3, mix],
                groups: THREADS / 256,
            };
            let mut times = [const { Vec::new() }; 2];
            let mut sums = [const { Vec::new() }; 2];
            for turn in 0..20 {
                for (i, &p) in both.iter().enumerate() {
                    let keep = if turn == 0 { THREADS as usize } else { 1 };
                    let (dst, _, ms) = rig.run((p, rig.layout), &run, keep);
                    if turn == 0 {
                        sums[i] = dst;
                    } else {
                        times[i].push(ms);
                    }
                }
            }
            assert!(sums[0] == sums[1], "{k} words, {what}");
            let [a, b] = times.map(|mut t| {
                t.sort_unstable_by(f64::total_cmp);
                t[t.len() / 2]
            });
            eprintln!("{k} words, {what}: {a:.3} ms, grouped {b:.3}");
        }
        used.extend(both);
    }
    rig.free(used);
    vvl_clean();
}

/// Primes the shader cache and the translation cache with `program` as what
/// `container` translates to; its key.
fn prime(b: &Backend, container: &[u8], program: &str) -> Key {
    // (nothing reads it: it keys the translation)
    let dxil = [b"bda group test: ", container].concat();
    let key = Key::new(
        &dxil,
        Stage::Compute,
        &root(),
        &Target::default(),
        revision(),
    );
    let spirv = Spirv {
        words: words(program),
        wave_size: 0,
    };
    b.cache.put(&key, &spirv).expect("cached");
    let user = |index| UserData {
        index,
        slot: 0,
        root: RootType::Constants,
        dword: index,
    };
    let host = HostShader {
        stage: HwStage::Cs,
        dxil,
        user_data: (0..4).map(user).collect(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![0],
        root_uavs: vec![1],
        root_indexed_views: Vec::new(),
        record_srvs: Vec::new(),
        half_views: Vec::new(),
    };
    let translated = Translated {
        host,
        used: Vec::new(),
        stores: true,
    };
    prime_translation("compute", container, translated);
    key
}

/// A compute pipeline of the title's, its program in the translation cache as
/// the emitter left it: the entry stays, its grouped form stands beside it
/// (or, switched off, does not), and the pipeline does what it should.
fn from_the_title(grouped: bool) {
    let b = backend();
    // (one each: the cache is there from one run to the next)
    let container = format!("bda group test container: {grouped}").into_bytes();
    let key = prime(b, &container, PROBE_4);
    let head = ComputeHead {
        root: std::ptr::null(),
        stage: Bytecode {
            code: container.as_ptr(),
            size: container.len(),
        },
    };
    let mut p: This = std::ptr::null();
    let made = create_compute(std::ptr::null(), &head, &PIPELINE_IIDS[0], &mut p);
    assert_eq!(made, S_OK);
    let pso = vk_of(p).expect("a vk pipeline");
    let ticket = pso.compute_ticket();
    let ticket = ticket.unwrap_or_else(|| panic!("refused: {:?}", pso.refused()));
    assert_eq!(pso.compute_root(), Some(&root()));
    let pipeline = b.compile.wait(ticket).expect("made");

    let before = words(PROBE_4);
    assert_eq!(b.cache.get(&key).expect("as it was").words, before);
    let beside = b.cache.get(&Key(name(&key.0))).map(|s| s.words);
    let after = coalesce(&before).map(|(words, _)| words);
    assert_eq!(beside, after.filter(|_| grouped));

    let rig = Rig::new(b);
    let run = Run {
        src: Some(34),
        dst: 256,
        ud: [0; 4],
        groups: 1,
    };
    let (seen, ..) = rig.run((pipeline.pipeline, pipeline.layout), &run, DST_WORDS);
    for i in 0..256u32 {
        let at = i / 4 + i % 4;
        let want = if at < 34 { rig.words[at as usize] } else { 0 };
        assert_eq!(seen[i as usize], want, "word {i}");
    }
    rig.free([]);
    vvl_clean();
    assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
}

#[test]
fn gpu_vk_a_title_pipeline_gets_its_loads_grouped() {
    if in_vk_with(&[("VICTORY_VK_W30_BDA_GROUP", "1")]) {
        from_the_title(true);
    }
}

#[test]
fn gpu_vk_switched_off_a_title_pipeline_keeps_its_loads() {
    if in_vk_with(&[("VICTORY_VK_W30_BDA_GROUP", "0")]) {
        from_the_title(false);
    }
}
