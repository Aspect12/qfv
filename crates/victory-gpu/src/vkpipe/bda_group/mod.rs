//! One room check for a group of root-view loads
//! (`VICTORY_VK_W30_BDA_GROUP`, on by default; `=0` off).
//!
//! With `VICTORY_VK_W30_BDA_ROOTS` a stage reads the title's root views
//! through their addresses, and `victory-shader` has it ask of every 32-bit
//! word whether the view's room holds it: a compare, a 64-bit select of the
//! address and a select of the value, four times for a row of four words.
//! That is the slowest way there is to read a buffer on an RTX 3070 Ti.
//! [`spirv`] has the words of one row ask once and read as they are; only a
//! row that is not wholly in the room is read the old way, so the values are
//! the same bit for bit.
//!
//! The pass runs on a stage's words once they are out of the translation
//! cache, beside `guard_simplify`: a change of `victory-shader` itself would
//! make every player translate every program again. It is quick enough to run
//! each time, so nothing is kept of the stages it leaves alone. One it
//! changes goes by a name of its own ([`name`]) and is put into the cache
//! under it, for `VICTORY_VK_SPIRV_DROP` to read the words from again.

use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use super::*;

mod spirv;

/// Part of [`name`]: another for every change of what [`spirv`] writes.
const REVISION: &[u8] = b"bda-group/1";

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| is_on(std::env::var("VICTORY_VK_W30_BDA_GROUP").ok().as_deref()))
}

fn is_on(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// What the warm-up's stamp says of the switch: nothing for the default.
pub(crate) fn bda_group_stamp(value: Option<&str>) -> Option<&'static str> {
    (!is_on(value)).then_some("bda-group=0")
}

/// Stages looked at, those changed, their groups and the loads in those, and
/// the nanoseconds all of it took.
static LOOKED_AT: AtomicU64 = AtomicU64::new(0);
static MODULES: AtomicU64 = AtomicU64::new(0);
static GROUPS: AtomicU64 = AtomicU64::new(0);
static LOADS: AtomicU64 = AtomicU64::new(0);
static NANOS: AtomicU64 = AtomicU64::new(0);

/// The stage `s` that goes by `key` with its root-view loads in groups, and
/// what it goes by then; both as they were where there is nothing to group.
pub(super) fn group(b: &Backend, s: Spirv, key: [u8; 32]) -> (Spirv, [u8; 32]) {
    if !on() {
        return (s, key);
    }
    let began = Instant::now();
    let made = spirv::coalesce(&s.words);
    let ns = began.elapsed().as_nanos() as u64;
    let ns = NANOS.fetch_add(ns, Relaxed) + ns;
    let looked_at = LOOKED_AT.fetch_add(1, Relaxed) + 1;
    let Some((words, stats)) = made else {
        return (s, key);
    };
    let modules = MODULES.fetch_add(1, Relaxed) + 1;
    let groups = GROUPS.fetch_add(stats.groups.into(), Relaxed) + u64::from(stats.groups);
    let loads = LOADS.fetch_add(stats.loads.into(), Relaxed) + u64::from(stats.loads);
    if modules == 1 || modules.is_multiple_of(50) {
        tracing::info!(
            modules,
            groups,
            loads_coalesced = loads,
            us = ns / 1000,
            looked_at,
            "vk bda_group (VICTORY_VK_W30_BDA_GROUP=0 off): root-view loads behind one room check a group"
        );
    }
    let s = Spirv {
        words,
        wave_size: s.wave_size,
    };
    let key = name(&key);
    let entry = Key(key);
    if !b.cache.has(&entry)
        && let Err(e) = b.cache.put(&entry, &s)
    {
        tracing::debug!(error = %e, "vk: a stage with grouped loads not cached");
    }
    (s, key)
}

/// What the stage that goes by `of` goes by with its loads in groups: the
/// pass makes the same of the same words.
fn name(of: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(REVISION);
    h.update(of);
    *h.finalize().as_bytes()
}

#[cfg(test)]
mod card_tests;
#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod interp;
#[cfg(test)]
mod tests;
