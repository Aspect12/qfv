//! A card probe (ignored; run by name): what pipelines take of the card's
//! memory, whether destroying them gives it back, and what making one again
//! costs. `VICTORY_PIPE_PROBE_DIR` names a folder of compute programs
//! (`*.spv`; others are left out); `VICTORY_VK_MEMREPORT=1` adds the driver's
//! own count. On Linux (595.99) neither moves with 1,200 pipelines.

use std::time::Instant;

use ash::vk;

use super::{Layouts, WithRobustness, robustness};
use crate::testkit::Kit;

/// Variants of each program.
const KINDS: u32 = 200;

/// Where a compute program's `LocalSize` has its z (`None`: no compute
/// program, or its size is no literal).
fn local_size_z(w: &[u32]) -> Option<usize> {
    let mut i = 5;
    while i < w.len() && w[i] >> 16 != 0 {
        // `OpExecutionMode %main LocalSize x y z`.
        if w[i] & 0xffff == 16 && w.get(i + 2) == Some(&17) {
            return (i + 5 < w.len()).then_some(i + 5);
        }
        i += (w[i] >> 16) as usize;
    }
    None
}

#[test]
#[ignore = "a probe: compiles a folder of programs"]
fn vk_gpu_pipeline_memory_probe() {
    let Some(dir) = std::env::var_os("VICTORY_PIPE_PROBE_DIR") else {
        return;
    };
    let Some(k) = Kit::for_test() else { return };
    let (dev, d) = (&k.dev, &k.dev.device);
    let cache_dir = std::env::temp_dir().join(format!("vk-pipe-mem-{}", std::process::id()));
    std::fs::create_dir_all(&cache_dir).unwrap();
    let heap = crate::desc::Heap::new(dev, 1024).unwrap();
    let samplers = crate::desc::SamplerHeap::new(dev, 16, &cache_dir).unwrap();
    let layouts = Layouts::new(
        dev,
        heap.set_layout,
        samplers.set_layout,
        heap.root_views.set_layout,
    );
    let layout = layouts.for_push_bytes(d, 256).unwrap();
    // Each program in `KINDS` variants, a workgroup size apart: the driver
    // makes one pipeline of equal ones.
    let programs: Vec<Vec<u32>> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| std::fs::read(e.ok()?.path()).ok())
        .map(|b| {
            let words = b.chunks_exact(4);
            let word = |c: &[u8]| u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            words.map(word).collect::<Vec<u32>>()
        })
        .filter_map(|w| local_size_z(&w).map(|z| (w, z)))
        .flat_map(|(w, z)| {
            (0..KINDS).map(move |k| {
                let mut w = w.clone();
                w[z] += k;
                w
            })
        })
        .collect();
    let used = || crate::mem::budget_fast(dev).device_usage as f64 / (1 << 20) as f64;
    // All of them, on `threads` threads: the pipelines and each one's ms.
    let make = |threads: usize| -> Vec<(vk::Pipeline, f64)> {
        std::thread::scope(|s| {
            let each = programs.len().div_ceil(threads).max(1);
            let one = |w: &Vec<u32>| {
                let info = vk::ShaderModuleCreateInfo::default().code(w);
                let t = Instant::now();
                // SAFETY: valid create infos; the module goes once the
                // pipeline is made.
                unsafe {
                    let m = d.create_shader_module(&info, None).unwrap();
                    let mut rob = robustness(false);
                    let stage = vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::COMPUTE)
                        .module(m)
                        .name(c"main")
                        .with_robustness(&mut rob);
                    let ci = [vk::ComputePipelineCreateInfo::default()
                        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
                        .stage(stage)
                        .layout(layout)];
                    let p = d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
                    d.destroy_shader_module(m, None);
                    p.ok().map(|p| (p[0], t.elapsed().as_secs_f64() * 1e3))
                }
            };
            let hands: Vec<_> = programs
                .chunks(each)
                .map(|ws| s.spawn(move || ws.iter().filter_map(one).collect::<Vec<_>>()))
                .collect();
            hands.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    };
    let destroy = |ps: Vec<vk::Pipeline>| {
        for p in ps {
            // SAFETY: ours, never used by the card.
            unsafe { d.destroy_pipeline(p, None) };
        }
    };
    let bytes: usize = programs.iter().map(|w| w.len() * 4).sum();
    eprintln!(
        "probe: {} programs, {} KB of SPIR-V each on average, card memory {:.1} MB",
        programs.len(),
        bytes / programs.len().max(1) / 1024,
        used()
    );
    for (what, threads) in [("first", 12), ("again", 1), ("once more", 1)] {
        let made = make(threads);
        let mut ms: Vec<f64> = made.iter().map(|m| m.1).collect();
        ms.sort_by(f64::total_cmp);
        let at = |q: f64| ms[((ms.len() as f64 * q) as usize).min(ms.len() - 1)];
        let all = used();
        let report = crate::vram::report();
        // Cold ones among warm ones, as an eviction finds them.
        let (go, stay): (Vec<_>, Vec<_>) =
            made.into_iter().enumerate().partition(|(i, _)| i % 2 == 0);
        destroy(go.into_iter().map(|(_, m)| m.0).collect());
        let half = used();
        destroy(stay.into_iter().map(|(_, m)| m.0).collect());
        eprintln!(
            "probe: made {what} ({threads} threads): ms each p50 {:.2} p90 {:.2} p99 {:.2} max {:.2}; \
             card memory with all {all:.1} MB, half {half:.1}, none {:.1}; with all: {report}; with none: {}",
            at(0.5),
            at(0.9),
            at(0.99),
            at(1.0),
            used(),
            crate::vram::report()
        );
    }
    layouts.destroy(dev);
    heap.destroy(dev);
    samplers.destroy(dev);
    let _ = std::fs::remove_dir_all(&cache_dir);
}
