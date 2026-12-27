//! Wave 22A (`VICTORY_VK_W22A_OPT`, a bitmask; default [`DEFAULT`], `=0` the
//! behaviour before it):
//!
//! - [`ARENA`]: a reused command arena's pool is reset without
//!   `RELEASE_RESOURCES` (the production `release` mode), except after a
//!   large recording and on every [`ARENA_RELEASE_EVERY`]th reuse, so what a
//!   pool holds stays bounded by its recent recordings. Run 2098 (house-pan,
//!   by lap): `vk-arena-reset` 4.45 -> 2.85 ms a frame, release resets
//!   ~58k -> ~8-14k per 10 s, VRAM and commit maxima unchanged, picture
//!   clean.
//!   Since run 2906 (3.0-8.2 ms a frame still) a large recording's memory is
//!   kept too, and given back on every 256th reuse ([`release_every`],
//!   `VICTORY_VK_ARENA_RELEASE_EVERY`), within [`KEPT_CALLS`] for all pools
//!   together ([`Kept`]); past that the rule above holds.
//!
//! Measured and dropped in the same run (not in this build): eliding title
//! barriers implied by an earlier emitted one (0 elisions in the game: no
//! mid-pass title barrier was implied), and keeping queued value writes
//! past indirect calls that don't read them (the flushes only moved to the
//! next title barrier or segment end: value flushes and `ALL_COMMANDS`
//! barriers unchanged, value pass breaks doubled).
//!
//! The arena reset reads the mask per reset; the bench A/B flips it per lap
//! ([`set_on`]).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Arena resets keep the pool's memory (bounded release). The value is
/// the bit run 2098 measured.
pub const ARENA: u32 = 4;
/// Every bit this build knows.
pub const ALL: u32 = ARENA;
/// The bits on when `VICTORY_VK_W22A_OPT` is unset.
pub const DEFAULT: u32 = ALL;

/// The rule of before, which still holds past [`KEPT_CALLS`]: an arena's
/// pool gives its memory back on this reuse count, and after a recording of
/// more than two command buffers or [`LARGE`] calls.
pub const ARENA_RELEASE_EVERY: u32 = 8;
const LARGE: u32 = 4096;

/// `VICTORY_VK_ARENA_RELEASE_EVERY` (256; 64 before Goal25 wave 8B): an arena's pool gives its memory back
/// on every so many reuses. `0`: the rule of before, on every 8th and after
/// each large recording.
///
/// Why: a reset that gives the memory back takes 14 us for 500 calls and 300
/// for 12,000, one that keeps it 1 to 20 (`vk_gpu_p99_bench_arena_resets`). On
/// every 64th they were a sixth of all that resets take; what the pools hold
/// together is bounded by [`KEPT_CALLS`], not by this.
pub fn release_every() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        every(
            std::env::var("VICTORY_VK_ARENA_RELEASE_EVERY")
                .ok()
                .as_deref(),
        )
    })
}

fn every(v: Option<&str>) -> u32 {
    v.and_then(|v| v.trim().parse().ok()).unwrap_or(256)
}

/// The calls that all pools of a device keep memory for, at most, beyond what
/// the rule of before kept: some 384 MB of the process, at 0.5 KB a call
/// (`vk_gpu_p99_bench_arena_memory`). `VICTORY_VK_ARENA_KEPT_CALLS`, in
/// thousands of 1,024 (`256`: the bound of before).
///
/// A list gets whichever pool is free, so in time most pools have recorded a
/// long one, and keep room for it: the pools of three frames in flight pass
/// 256K (`vk_cpu_p99_more_kept_calls_are_fewer_releases`), and past it every
/// long recording gives its memory back, 25 us for each 1,000 calls against
/// 0.8. The memory does not leave the process then: the driver has it for the
/// next pool that grows.
pub const KEPT_CALLS: u64 = 768 << 10;

/// The bound in force ([`KEPT_CALLS`]).
pub fn kept_calls() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| kept_of(std::env::var("VICTORY_VK_ARENA_KEPT_CALLS").ok().as_deref()))
}

/// (At most 4M calls, 2 GB.)
fn kept_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(KEPT_CALLS, |k| k.min(4 << 10) << 10)
}

/// What the pools keep: the calls of the longest recording of each since it
/// last gave its memory back, added up.
#[derive(Debug, Default)]
pub struct Kept(AtomicU64);

impl Kept {
    /// The calls kept for now.
    pub fn calls(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    /// Whether a pool's reset keeps its memory: reuse `reuses` of it, after a
    /// recording of `recorded` calls in `used` command buffers. `mine`: what
    /// the pool keeps, of all of [`Self::calls`].
    pub fn keep(
        &self,
        every: u32,
        reuses: u32,
        used: usize,
        recorded: u32,
        mine: &mut u32,
    ) -> bool {
        self.keep_within(kept_calls(), every, reuses, used, recorded, mine)
    }

    fn keep_within(
        &self,
        most: u64,
        every: u32,
        reuses: u32,
        used: usize,
        recorded: u32,
        mine: &mut u32,
    ) -> bool {
        let had = u64::from(*mine);
        let want = recorded.max(*mine);
        // (A race of two resets passes the bound by one recording.)
        let fits = self.calls().saturating_sub(had) + u64::from(want) <= most;
        let before = used <= 2 && recorded <= LARGE && !reuses.is_multiple_of(ARENA_RELEASE_EVERY);
        let keep = before || (every != 0 && fits);
        let keep = keep && (every == 0 || !reuses.is_multiple_of(every));
        *mine = if keep { want } else { 0 };
        self.0.fetch_add(u64::from(*mine), Ordering::Relaxed);
        self.0.fetch_sub(had, Ordering::Relaxed);
        keep
    }
}

/// Not read yet.
const UNREAD: u32 = u32::MAX;
static MASK: AtomicU32 = AtomicU32::new(UNREAD);

/// The mask the environment asks for (`VICTORY_VK_W22A_OPT`: decimal or
/// `0x` hex; unset or unparsable: [`DEFAULT`]).
fn env_mask() -> u32 {
    static M: OnceLock<u32> = OnceLock::new();
    *M.get_or_init(|| {
        let m = std::env::var("VICTORY_VK_W22A_OPT")
            .ok()
            .and_then(|v| parse(&v))
            .unwrap_or(DEFAULT);
        tracing::info!(mask = m, "vk VICTORY_VK_W22A_OPT (Wave 22A arena resets)");
        m
    })
}

fn parse(v: &str) -> Option<u32> {
    let v = v.trim();
    let n = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(h) => u32::from_str_radix(h, 16).ok()?,
        None => v.parse::<u32>().ok()?,
    };
    Some(n & ALL)
}

/// The bits on now.
#[inline]
pub fn opt() -> u32 {
    match MASK.load(Ordering::Relaxed) {
        UNREAD => {
            let m = env_mask();
            let _ = MASK.compare_exchange(UNREAD, m, Ordering::Relaxed, Ordering::Relaxed);
            MASK.load(Ordering::Relaxed)
        }
        m => m,
    }
}

/// The bench A/B (`VICTORY_BENCH_AB=VICTORY_VK_W22A_OPT`): on is the
/// environment's mask ([`DEFAULT`] if it asks for none), off is 0.
pub fn set_on(on: bool) {
    let m = if on {
        match env_mask() {
            0 => DEFAULT,
            m => m,
        }
    } else {
        0
    };
    MASK.store(m, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_p99_pools_keep_their_memory_within_a_bound() {
        assert_eq!(
            (every(None), every(Some("8")), every(Some("0"))),
            (256, 8, 0)
        );
        // Pools of four sizes, some past the old rule, for 640 reuses each.
        let run = |every: u32, pools: u32| {
            let (kept, mut most, mut released) = (Kept::default(), 0, 0);
            let mut mine = vec![0; pools as usize];
            for reuse in 1..=640 {
                for (p, mine) in mine.iter_mut().enumerate() {
                    let recorded = [300, 2000, 5000, 12_000][p % 4];
                    let used = [1, 1, 3, 6][p % 4];
                    released += u32::from(!kept.keep(every, reuse, used, recorded, mine));
                    most = most.max(kept.calls());
                }
            }
            assert_eq!(kept.calls(), mine.iter().map(|m| u64::from(*m)).sum());
            (released, most)
        };
        // Before: every large recording and every 8th of the others.
        let (before, _) = run(0, 40);
        assert_eq!(before, 20 * 640 + 20 * 80);
        let (now, most) = run(64, 40);
        assert_eq!(now, 40 * 10);
        assert!(most <= KEPT_CALLS);
        // More than fits: what does not goes by the old rule, and that keeps
        // no more than it did.
        let (many, most) = run(64, 1200);
        assert!(many < before * 30 && many > 1200 * 10, "{many}");
        assert!(most <= KEPT_CALLS + 600 * 2000, "{most}");
    }

    /// Lists of all lengths, each in whichever of 240 pools is free: what the
    /// resets take by the bound (1 us and 0.8 ns a call kept, 3 us and 25 ns
    /// given back: `vk_gpu_p99_bench_arena_resets`).
    #[test]
    fn vk_cpu_p99_more_kept_calls_are_fewer_releases() {
        const FRAMES: u32 = 4000;
        assert_eq!(kept_of(None), KEPT_CALLS);
        assert_eq!(kept_of(Some("256")), 256 << 10);
        assert_eq!(kept_of(Some("999999999")), 4 << 20);
        let run = |bound: u64, every: u32| {
            let kept = Kept::default();
            let mut free: Vec<(u32, u32)> = vec![(0, 0); 240];
            let mut busy = std::collections::VecDeque::new();
            let (mut us, mut most, mut seed) = (0.0, 0, 1u64);
            for _ in 0..FRAMES {
                let mut lists = Vec::new();
                for _ in 0..60 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let r = (seed >> 33) as u32;
                    let calls = match r % 20 {
                        0 => 3000 + r % 6000,
                        1..4 => 400 + r % 2100,
                        _ => 5 + r % 145,
                    };
                    lists.push((free.pop().unwrap(), calls));
                }
                busy.push_back(lists);
                if busy.len() > 3 {
                    for ((mut mine, reuse), calls) in busy.pop_front().unwrap() {
                        let held = mine.max(calls);
                        let keep = kept.keep_within(bound, every, reuse + 1, 1, calls, &mut mine);
                        us += match keep {
                            true => 1.0 + 0.8e-3 * f64::from(calls),
                            false => 3.0 + 25e-3 * f64::from(held),
                        };
                        most = most.max(kept.calls());
                        free.push((mine, reuse + 1));
                    }
                }
            }
            eprintln!(
                "{}K kept, every {every}: {:.0} us a frame, {}K calls at most",
                bound >> 10,
                us / f64::from(FRAMES),
                most >> 10
            );
            (us, most)
        };
        let (before, most_before) = run(256 << 10, 64);
        let (now, most) = run(KEPT_CALLS, 64);
        let (rarer, most_rarer) = run(KEPT_CALLS, every(None));
        assert!(rarer < now && most_rarer < KEPT_CALLS + (64 << 10));
        assert!(now < 0.8 * before, "{before} {now}");
        assert!(most_before > 256 << 10, "the old rule keeps past its bound");
        assert!(most < KEPT_CALLS + (64 << 10), "{most}");
    }

    #[test]
    fn vk_cpu_w22a_mask_parses() {
        assert_eq!(parse("0"), Some(0));
        assert_eq!(parse("4"), Some(ARENA));
        assert_eq!(parse("7"), Some(ARENA), "dropped bits are ignored");
        assert_eq!(parse("0x4"), Some(ARENA));
        assert_eq!(parse(" 3 "), Some(0));
        assert_eq!(parse("on"), None);
    }
}
