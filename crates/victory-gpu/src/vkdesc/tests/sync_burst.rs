//! A burst of written pages, as streaming leaves behind: what a page costs, and
//! how long the submitting thread waits for the last ones.

use super::*;
use crate::descriptor::sync_pull::tests::{OFF, PIECE_KB, sync_range, tail_behind};
use std::time::Duration;

const PAGES: u32 = 256;
const SLOTS: u32 = PAGES * 128;

/// A small generator (xorshift).
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

struct Burst {
    views: TitleHeap,
    _cpu: TitleHeap,
    /// Constant views, placed buffer views, texture views.
    records: [Vec<[u8; 32]>; 3],
    rng: Rng,
}

impl Burst {
    fn new() -> Burst {
        let _ = backend();
        let mem = victory_vk::platform::host_alloc(SLOTS as usize * 32, false).expect("memory");
        let views = make_heap(0, SLOTS, true, Some(mem.ptr as usize));
        let cpu = make_heap(0, 16, false, None);
        let data = (title() + MIB) as u64;
        let at = cpu.handle(0);
        let made = |make: &dyn Fn()| {
            make();
            record_at(at)
        };
        let cbvs = (0..2048u64)
            .map(|i| made(&|| create_cbv(at, data + i * 256, 256)))
            .collect();
        let placed = (0..2048u64)
            .map(|i| {
                made(&|| {
                    let view = srv_words(0, 64, 16, 0, 0, data + i * 1024);
                    create_placed(false, buffer_resource(1024), view, at);
                })
            })
            .collect();
        let textures = (0..512)
            .map(|_| {
                let t = committed_texture(1, 0);
                made(&|| make_srv(t, srv_2d(), at))
            })
            .collect();
        Burst {
            views,
            _cpu: cpu,
            records: [cbvs, placed, textures],
            rng: Rng(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn heap(&self) -> (usize, u64, u64) {
        let start = self.views.start;
        (self.views.at(), start, start + u64::from(SLOTS) * 32)
    }

    /// The title writes new records into three of four slots, of each kind as
    /// often as `mix` says.
    fn write(&mut self, mix: [usize; 3]) {
        let all: usize = mix.iter().sum();
        for i in 0..SLOTS {
            if self.rng.below(4) == 0 {
                continue;
            }
            let n = self.rng.below(all);
            let kind = usize::from(n >= mix[0]) + usize::from(n >= mix[0] + mix[1]);
            let r = &self.records[kind];
            write_raw(self.views.handle(i), r[self.rng.below(r.len())]);
        }
    }

    /// The median time 4 KiB of records take over `rounds` bursts of `kb` KiB, in
    /// us.
    fn cost(&mut self, mix: [usize; 3], kb: u32, rounds: usize, threads: usize) -> f64 {
        let start = self.views.start;
        let mut took: Vec<Duration> = (0..rounds)
            .map(|_| {
                self.write(mix);
                let t = sync_range(self.heap(), (start, start + u64::from(kb) * 1024), threads);
                // The card's records go out with a list.
                run_an_empty_list();
                t
            })
            .collect();
        took.sort_unstable();
        took[rounds / 2].as_secs_f64() * 1e6 * 4.0 / f64::from(kb)
    }
}

/// Constant views, placed buffer views and texture views as a page of the
/// title's tables has them.
const MIX: [usize; 3] = [6, 4, 2];

/// The pools as on a processor with six cores and twelve threads, whatever this
/// one has.
const SIX_CORES: (&str, &str) = (
    "VICTORY_CPU_TOPOLOGY",
    "lps=12,cores=6,home=6,domains=1,asym=0",
);

fn costs(how: &str) {
    let mut burst = Burst::new();
    crate::descriptor::ALL_IN_RING.store(true, Relaxed);
    for (kinds, mix, kb) in [
        ("constants", [1, 0, 0], 1024),
        ("buffers", [0, 1, 0], 1024),
        ("textures", [0, 0, 1], 1024),
        ("mixed", MIX, 1024),
        ("mixed", MIX, 512),
    ] {
        burst.cost(mix, kb, 2, 6);
        // Whole pages by chunks of four are what a sync did before.
        let us =
            [(true, 64), (false, 64), (false, 16), (false, 8), (false, 4)].map(|(off, piece)| {
                OFF.store(off, Relaxed);
                PIECE_KB.store(piece, Relaxed);
                let us = [1, 6].map(|threads| burst.cost(mix, kb, 11, threads));
                // `VICTORY_VK_SYNC_PATH_CYC=1`: where the time went.
                if sync_cyc_on() {
                    eprintln!("{kinds}, {piece} KiB: {:?}", sync_cyc_line());
                }
                format!("{:.1} {:.1}", us[0], us[1])
            });
        eprintln!(
            "{how}, {kb} KiB of {kinds}, us for 4 KiB of records on 1 and 6 threads: before {}; \
             pages one at a time {}, in 16 KiB {}, 8 KiB {}, 4 KiB {}",
            us[0], us[1], us[2], us[3], us[4]
        );
    }
    vvl_clean();
}

#[test]
fn gpu_vk_p99_bench_a_burst_of_pages_on_the_cpu() {
    if in_vk_with(&[("VICTORY_VK_GPU_DESC_XLAT", "0"), SIX_CORES]) {
        costs("cpu");
    }
}

#[test]
fn gpu_vk_p99_bench_a_burst_of_pages_for_the_card() {
    if in_vk_with(&[("VICTORY_VK_GPU_DESC_XLAT", "force"), SIX_CORES]) {
        costs("card");
    }
}

// A background thread that is held up for 2 ms in each page: the submitting
// thread does all others, and waits for the one it is in. Before, for the rest of
// its four as well.
#[test]
fn gpu_vk_a_sync_waits_for_one_page_of_a_held_up_thread() {
    if !in_vk_with(&[("VICTORY_VK_GPU_DESC_XLAT", "0")]) {
        return;
    }
    const HELD: Duration = Duration::from_millis(2);
    let mut burst = Burst::new();
    let start = burst.views.start;
    let mut tail = |off: bool| {
        OFF.store(off, Relaxed);
        PIECE_KB.store(if off { 64 } else { 8 }, Relaxed);
        let mut took: Vec<Duration> = (0..21)
            .map(|_| {
                burst.write(MIX);
                tail_behind(burst.heap(), (start, start + 64 * 4096), HELD)
            })
            .collect();
        took.sort_unstable();
        (took[10], took[20])
    };
    let (p50_off, max_off) = tail(true);
    let (p50_on, max_on) = tail(false);
    eprintln!(
        "tail behind it: chunks p50 {p50_off:?} max {max_off:?}, pages p50 {p50_on:?} max {max_on:?}"
    );
    assert!(p50_off > HELD * 2, "{p50_off:?}");
    assert!(p50_on < HELD * 2, "{p50_on:?}");
    // Every page was done by one of them.
    let before = counts();
    sync_range(burst.heap(), (start, start + 64 * 4096), 1);
    assert_eq!(since(before).raw_slots, 0);
    vvl_clean();
}
