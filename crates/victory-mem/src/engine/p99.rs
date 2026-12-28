//! The switches of the release's memory half in a streaming surge
//! (`drive-heavy`: `mem_before` was the longest phase of nearly every frame
//! past 40 ms), each on unless `0`:
//!
//! - `VICTORY_MEM_DONE_STAGGER` (`page.rs`): the per-frame name bits are
//!   cleared a share a frame, not all of them one frame in 16.
//! - `VICTORY_VK_UNKEPT_LINEAR`: [`Engine::take_unkept`](super::Engine::take_unkept)
//!   looks the re-armed hot runs up in a set and merges them into the pushes
//!   in one pass. It compared every kept run with every re-armed one, and
//!   moved the rest of the pushes for each it put back.
//! - `VICTORY_VK_ARM_SPLIT_BACKED`: a release that newly backs pages protects
//!   those under their protect shards, and the units it only re-arms on the
//!   `vk-arm` helper without them
//!   ([`Engine::arm_split_backed`](super::Engine::arm_split_backed)).
//! - `VICTORY_VK_ARM_FRESH_ASYNC`: such a release leaves the newly backed
//!   pages to `vk-arm` as well, [`ARM_CHUNK`] at a time, and copies each page
//!   once its own protect is done
//!   ([`Engine::arm_split_fresh`](super::Engine::arm_split_fresh)). A burst of
//!   3,600 pages was 30 ms of protects before anything else of the release.
//! - `VICTORY_VK_ARM_HELP`: who waits for a protect that `vk-arm` has not begun
//!   does it, [`ARM_CHUNK_SHARED`] new pages at a time. The submitting thread
//!   slept until `vk-arm` got a processor, and the pool that copies the new
//!   pages went at the pace of the one thread that guards them.
//! - `VICTORY_VK_ARM_COALESCE`: the new pages are guarded in the order of
//!   their addresses, a run of them (up to [`ARM_RUN_MAX`]) at once, where that
//!   takes fewer OS calls (`engine/arm_parts.rs`).
//! - `VICTORY_VK_REL_PAR_MIN_KB` (512; `0`: no floor): fewer bytes are hashed
//!   on the submitting thread. Waking the pool cost more than it saved.
//! - `VICTORY_MEM_NAME_COVER`: `begin_submission` passes over a strong name
//!   inside a wide one ([`NAME_COVER_MIN`]) of the same call. Root views run to
//!   the end of their home, GiBs, in nearly every list, and each walked the
//!   named bits of all of it again.
//! - `VICTORY_MEM_CLAIM_MERGE`: a claim finds the carried hot runs on its pages
//!   by one walk of both lists. It searched its pages for every hot run, a
//!   thousand and more, and made the carry anew though it hardly ever took one.
//!
//! Each gives the same answer as the code it stands in for.

use std::sync::OnceLock;

use crate::{PhysPage, PhysRange};

fn on(cell: &OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| std::env::var(name).map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_VK_UNKEPT_LINEAR` (default on).
pub fn unkept_linear_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on(&ON, "VICTORY_VK_UNKEPT_LINEAR")
}

/// `VICTORY_VK_ARM_SPLIT_BACKED` (default on).
pub fn arm_split_backed_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on(&ON, "VICTORY_VK_ARM_SPLIT_BACKED")
}

/// `VICTORY_VK_ARM_FRESH_ASYNC` (default on).
pub fn arm_fresh_async_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on(&ON, "VICTORY_VK_ARM_FRESH_ASYNC")
}

/// `VICTORY_VK_ARM_HELP` (default on).
pub fn arm_help_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on(&ON, "VICTORY_VK_ARM_HELP")
}

/// `VICTORY_VK_ARM_COALESCE` (default on).
pub fn arm_coalesce_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on(&ON, "VICTORY_VK_ARM_COALESCE")
}

/// `VICTORY_MEM_NAME_COVER` (default on).
pub fn name_cover_on() -> bool {
    #[cfg(test)]
    if let Some(on) = NAME_COVER.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    on(&ON, "VICTORY_MEM_NAME_COVER")
}

/// `VICTORY_MEM_CLAIM_MERGE` (default on).
pub fn claim_merge_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on(&ON, "VICTORY_MEM_CLAIM_MERGE")
}

#[cfg(test)]
thread_local! {
    /// The calling thread's own setting of `VICTORY_MEM_NAME_COVER`.
    pub(super) static NAME_COVER: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// A name this long is remembered for the rest of the call: its bits are a
/// word at least, and a look at the few ranges kept costs less.
pub const NAME_COVER_MIN: u64 = 64 * crate::PAGE;

/// As [`ARM_CHUNK`], for the new pages of an arm that several threads share:
/// a thread that copies pages waits for no more than this many.
pub const ARM_CHUNK_SHARED: usize = 8;

/// The most pages of one run in a call of the protector. (From 64 on a call
/// takes every protect shard; it is one OS call then.)
pub const ARM_RUN_MAX: usize = 64;

/// The most pages one call of the protector gets from an arm on the helper, but
/// for a longer run (under 64, a call holds only its own pages' protect shards).
pub const ARM_CHUNK: usize = 32;

/// The fewest bytes the release hashes on its pool
/// (`VICTORY_VK_REL_PAR_MIN_KB`, default 512; none in this crate's tests).
pub fn par_min_bytes() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_VK_REL_PAR_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(if cfg!(test) { 0 } else { 512 })
            .saturating_mul(1024)
    })
}

/// Puts `back` into `runs` (in page and offset order), as inserting each in
/// turn before the first run not below it does: of equal places, the last
/// inserted comes first.
pub(super) fn merge_unkept(runs: &mut Vec<PhysRange>, mut back: Vec<PhysRange>) {
    let key = |r: &PhysRange| (r.page, r.offset);
    back.reverse();
    back.sort_by_key(key);
    let old = std::mem::take(runs);
    runs.reserve(old.len() + back.len());
    let mut back = back.into_iter().peekable();
    for r in old {
        while let Some(b) = back.next_if(|b| key(b) <= key(&r)) {
            runs.push(b);
        }
        runs.push(r);
    }
    runs.extend(back);
}

/// Takes out of `hot` the runs that touch a unit of `units` (the claim's, by
/// page) on a page not in `unbacked` (sorted). Both keep their order.
pub(super) fn take_claimed(
    hot: &mut Vec<PhysRange>,
    units: &[(PhysPage, u16)],
    unbacked: &[PhysPage],
) -> Vec<PhysRange> {
    let mut taken = Vec::new();
    // The first of `units` not below the run's page. The hot runs ascend, but
    // for a start over where the resting units' runs end.
    let (mut k, mut last) = (0, None);
    hot.retain(|r| {
        if last > Some(r.page) {
            k = 0;
        }
        last = Some(r.page);
        while units.get(k).is_some_and(|u| u.0 < r.page) {
            k += 1;
        }
        let on = units
            .get(k)
            .is_some_and(|u| u.0 == r.page && u.1 & crate::guard::unit_mask(r.offset, r.len) != 0)
            && unbacked.binary_search(&r.page).is_err();
        if on {
            taken.push(*r);
        }
        !on
    });
    taken
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PAGE, SectionId};

    /// The claimed runs and the rest are those a search of each run finds, in
    /// their order, for a carry with resting runs before the hot ones.
    #[test]
    fn p99_a_claim_takes_the_hot_runs_a_search_finds() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut below = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let pg = |n: u64| PhysPage {
            section: SectionId(1 + n as u32 / 40),
            page: n as u32 % 40,
        };
        let mut taken_n = 0;
        for _ in 0..2000 {
            let mut hot = Vec::new();
            for _ in 0..2 {
                let from = hot.len();
                for _ in 0..below(40) {
                    let unit = below(16);
                    let units = 1 + below(16 - unit);
                    hot.push(PhysRange {
                        page: pg(below(80)),
                        offset: (unit * PAGE / 16) as u32,
                        len: (units * PAGE / 16) as u32,
                    });
                }
                hot[from..].sort_unstable_by_key(|r| (r.page, r.offset));
            }
            let mut units = Vec::new();
            for n in 0..80 {
                match below(6) {
                    0 => units.push((pg(n), u16::MAX)),
                    1 => units.push((pg(n), 0x0ff0)),
                    _ => {}
                }
            }
            units.sort_unstable();
            let unbacked: Vec<_> = (units.iter().map(|u| u.0))
                .filter(|_| below(6) == 0)
                .collect();
            let (on, off): (Vec<_>, Vec<_>) = hot.iter().copied().partition(|r| {
                super::super::claims_hot_run(&units, r) && unbacked.binary_search(&r.page).is_err()
            });
            assert_eq!(take_claimed(&mut hot, &units, &unbacked), on);
            assert_eq!(hot, off);
            taken_n += on.len();
        }
        assert!(taken_n > 5000);
    }
}
