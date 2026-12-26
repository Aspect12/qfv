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
//!
//! Each gives the same answer as the code it stands in for.

use std::sync::OnceLock;

use crate::PhysRange;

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
