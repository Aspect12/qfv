//! `VICTORY_VK_HOT_EARLY` (on; `=0` off): the hot runs' hash started before
//! `begin_submission`, on another thread, while the release sends the ring's
//! DMA.
//!
//! The pre-judge (the parent module) was the longest part of the memory half
//! in half of the slow frames (`begin.hot`, 0.8 ms a release). It cannot be
//! left out: nothing but its bytes says whether an open unit was stored to.
//! But the submitting thread waits up to 0.6 ms for the ring's write-watch and
//! submits its DMA first, and the hash needs nothing of either.
//!
//! **Same answer.** The runs are the last arm's carry, and the release's lists
//! were recorded, and their bytes stored, before the release began: a hash from
//! then on has seen every store the lists read. A store after the hash is met
//! by the next release's, as one after the pre-judge's own hash is (the parent
//! module's doc). The verdicts are found in `begin_submission`, from the guard
//! table as it is then. If the carry changed meanwhile (a section dropped, a
//! page given back), the early hashes are left and the runs hashed there.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{ParRun, PrejudgeScratch, hot_prejudge_on};
use crate::PhysRange;
use crate::engine::{Engine, locked, p99};
use crate::guard::PrehashedRun;
use crate::sync::Mutex;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_HOT_EARLY").map_or(true, |v| v.trim() != "0"))
}

/// Early hashes used, and those left (the carry had changed), since the last
/// report.
pub(super) static USED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn take_report() -> String {
    let [used, left] = [0, 1].map(|i: usize| USED[i].swap(0, Relaxed));
    format!("early={}/{used}/{left}", u8::from(on()))
}

/// The hashes of a carry's hot runs ([`Engine::hash_hot_early`]).
pub struct HotHashes {
    runs: Vec<PhysRange>,
    pub(super) pre: Vec<Option<PrehashedRun>>,
    pub(super) par: bool,
}

/// The hashes for the next `begin_submission`.
pub(in crate::engine) type HotEarly = Mutex<Option<HotHashes>>;

impl Engine {
    /// The hot runs the next `begin_submission` will judge, if hashing them
    /// ahead is worth another thread.
    pub fn hot_early_runs(&self) -> Option<Vec<PhysRange>> {
        if !on() || !hot_prejudge_on() {
            return None;
        }
        let carry = locked(&self.carry);
        let bytes: u64 = carry.hot.iter().map(|r| u64::from(r.len)).sum();
        (bytes != 0 && bytes >= p99::par_min_bytes()).then(|| carry.hot.clone())
    }

    /// Hashes `runs` ([`hot_early_runs`](Self::hot_early_runs)) from their
    /// pages' bytes now. Any thread; no engine lock is held.
    pub fn hash_hot_early(&self, runs: Vec<PhysRange>, par: Option<ParRun<'_>>) -> HotHashes {
        let mut sc = PrejudgeScratch::default();
        let par = self.hash_hot(&runs, par, &mut sc);
        let pre = sc.pre;
        HotHashes { runs, pre, par }
    }

    /// Hands `h` to the next `begin_submission`, which must be that of the
    /// release that asked for it.
    pub fn set_hot_early(&self, h: Option<HotHashes>) {
        *locked(&self.hot_early) = h;
    }

    /// The hashes of exactly the runs `hot`, if they are there.
    pub(super) fn take_hot_early(&self, hot: &[PhysRange]) -> Option<HotHashes> {
        let h = locked(&self.hot_early).take()?;
        let same = h.runs == hot;
        USED[usize::from(!same)].fetch_add(1, Relaxed);
        same.then_some(h)
    }
}
