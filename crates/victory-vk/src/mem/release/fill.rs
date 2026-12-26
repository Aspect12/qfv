//! `VICTORY_VK_FILL_BESIDE` (on; `=0` off): the copies of a release's newly
//! backed pages run on the release's helpers while the submitting thread
//! hashes, judges and copies the pushed runs. It takes the pages that are left
//! once it is done.
//!
//! It waited for the fills first. Copying is the small part of one: a page may
//! only be read once its write guard is set, a call of some 8 us that the
//! copying threads make themselves or wait for
//! ([`ArmTicket::wait_fresh`](crate::mem::arm_async::ArmTicket::wait_fresh)).
//!
//! **Same bytes.** The two touch different staging: every piece is reserved by
//! the submitting thread before the fills begin, or by itself for the runs. A
//! page's guard comes before its bytes are read, whoever reads them. All of it
//! is over when the pages' bytes are given back.
//!
//! Two things that do not help, measured with the up ring's own memory
//! (`vk_gpu_p99_bench_fill_copy`, 3070 Ti): stores past the caches (as fast at
//! 1 to 256 pages), and the pool for fewer than [`MIN`] pages (7 pages: 49 us
//! on one thread, 72 on the pool).

/// The fewest pages the pool copies.
pub(super) const MIN: usize = 8;

/// More bytes of pushed runs than this are hashed on the pool, after the fills:
/// one thread would take longer than the fills do.
const HASH_MOST: u64 = 2 << 20;

/// Whether the fills go beside `hash_bytes` of pushed runs.
pub(super) fn beside(hash_bytes: u64) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    hash_bytes > 0
        && hash_bytes <= HASH_MOST
        && *ON.get_or_init(|| {
            std::env::var("VICTORY_VK_FILL_BESIDE").map_or(true, |v| v.trim() != "0")
        })
}

#[cfg(test)]
#[path = "fill_tests.rs"]
mod tests;
