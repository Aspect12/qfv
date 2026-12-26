//! What a release's prelude waited for, by name.
//!
//! The timeline shows a prelude that was submitted long ago and starts late,
//! but not which semaphore held it: a sparse bind has no command buffer, so
//! it is not on the timeline at all. Here every release tags its waits
//! ([`Tag`]), and
//! - the slow-frame line counts the waits of the frame that were not met yet
//!   when the batch was handed out ([`take_frame_waits`]), and gives the
//!   longest time from a `vkQueueBindSparse` to its landing;
//! - the timeline names, for each gap that a prelude ends, the wait that was
//!   met last inside it ([`blame`]). While the window is open each bind is
//!   followed by a small timestamp on the bind queue (`[bind]`), so its
//!   landing is on the timeline too.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use crate::mem::sparse::BindWhat;

/// The timeline a wait is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane {
    /// A title timeline (0 graphics, 1 compute, 2 transfer).
    Title(u8),
    /// A title queue's prelude timeline.
    Prelude(u8),
    Ring,
    Bind,
    /// The BCPack decoder's.
    Decode,
}

/// What a wait is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tag {
    SparseMap,
    SparseRemap,
    SparseRemapWaits,
    SparseRemapFull,
    SparseHeld,
    RingDma,
    Item,
    AsyncCompute,
    Graphics,
    BcpackDecode,
}

pub const TAGS: [Tag; 10] = [
    Tag::SparseMap,
    Tag::SparseRemap,
    Tag::SparseRemapWaits,
    Tag::SparseRemapFull,
    Tag::SparseHeld,
    Tag::RingDma,
    Tag::Item,
    Tag::AsyncCompute,
    Tag::Graphics,
    Tag::BcpackDecode,
];

impl Tag {
    pub fn bind(w: BindWhat) -> Tag {
        match w {
            BindWhat::Map => Tag::SparseMap,
            BindWhat::Remap => Tag::SparseRemap,
            BindWhat::RemapWaits => Tag::SparseRemapWaits,
            BindWhat::RemapFull => Tag::SparseRemapFull,
            BindWhat::Held => Tag::SparseHeld,
        }
    }

    /// A wait on title queue `q`'s work.
    pub fn queue(q: usize) -> Tag {
        match q {
            0 => Tag::Graphics,
            1 => Tag::AsyncCompute,
            _ => Tag::Item,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Tag::SparseMap => BindWhat::Map.name(),
            Tag::SparseRemap => BindWhat::Remap.name(),
            Tag::SparseRemapWaits => BindWhat::RemapWaits.name(),
            Tag::SparseRemapFull => BindWhat::RemapFull.name(),
            Tag::SparseHeld => BindWhat::Held.name(),
            Tag::RingDma => "ring_dma",
            Tag::Item => "item",
            Tag::AsyncCompute => "async_compute",
            Tag::Graphics => "graphics",
            Tag::BcpackDecode => "bcpack_decode",
        }
    }
}

/// One semaphore wait of a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitOn {
    pub lane: Lane,
    pub value: u64,
    pub tag: Tag,
}

/// Unmet waits per tag since the last [`take_frame_waits`].
static UNMET: [AtomicU64; TAGS.len()] = [const { AtomicU64::new(0) }; TAGS.len()];
/// The longest bind landing since then (ns).
static LAND_MAX: AtomicU64 = AtomicU64::new(0);

/// Counts `w` as not met when its batch was handed out.
pub(crate) fn note_unmet(w: &WaitOn) {
    UNMET[w.tag as usize].fetch_add(1, Relaxed);
}

/// A frame's waits, for the slow-frame line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameWaits {
    /// By [`TAGS`]' order.
    pub unmet: [u64; TAGS.len()],
    pub bind_land_max_ns: u64,
}

impl FrameWaits {
    /// `<tag>=<n>` of those not 0, then `bind_land_max=<ms>`.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for (t, n) in TAGS.iter().zip(self.unmet).filter(|(_, n)| *n > 0) {
            out += &format!("{}={n} ", t.name());
        }
        out + &format!("bind_land_max={:.1}", self.bind_land_max_ns as f64 / 1e6)
    }
}

/// The waits since the last call (they start again).
pub fn take_frame_waits() -> FrameWaits {
    FrameWaits {
        unmet: std::array::from_fn(|i| UNMET[i].swap(0, Relaxed)),
        bind_land_max_ns: LAND_MAX.swap(0, Relaxed),
    }
}

/// Binds handed to the driver and not seen landed: value, when, what.
static SENT: Mutex<VecDeque<(u64, Instant, BindWhat)>> = Mutex::new(VecDeque::new());
/// Per tag: `[binds landed, ns to land, the longest, of them over 4 ms]`.
static LANDED: [[AtomicU64; 4]; 5] = [const { [const { AtomicU64::new(0) }; 4] }; 5];

fn sent() -> MutexGuard<'static, VecDeque<(u64, Instant, BindWhat)>> {
    SENT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The driver has the bind that signals `value`.
pub(crate) fn bind_sent(value: u64, what: BindWhat) {
    let mut s = sent();
    // Nothing asks (no submitter: tests): the oldest go.
    if s.len() >= 1024 {
        s.pop_front();
    }
    s.push_back((value, Instant::now(), what));
}

/// The bind timeline has reached `done`. The times are to the call that saw
/// it (the watcher looks at every completion, and at least each ms while
/// something is waited for), so they are a little long.
pub(crate) fn bind_landed(done: u64) {
    let mut s = sent();
    while s.front().is_some_and(|b| b.0 <= done) {
        let (_, at, what) = s.pop_front().expect("front was Some");
        let ns = at.elapsed().as_nanos() as u64;
        let l = &LANDED[Tag::bind(what) as usize];
        l[0].fetch_add(1, Relaxed);
        l[1].fetch_add(ns, Relaxed);
        l[2].fetch_max(ns, Relaxed);
        l[3].fetch_add(u64::from(ns > 4_000_000), Relaxed);
        // Nothing waits for held binds.
        if what != BindWhat::Held {
            LAND_MAX.fetch_max(ns, Relaxed);
        }
    }
}

/// The 10 s line's `bind_land=`: `<tag>:<binds>/<mean ms>/<max ms>/<over
/// 4 ms>`.
pub fn take_land_report() -> String {
    let mut out = Vec::new();
    for (t, l) in TAGS.iter().zip(&LANDED) {
        let v: [u64; 4] = std::array::from_fn(|i| l[i].swap(0, Relaxed));
        if v[0] > 0 {
            out.push(format!(
                "{}:{}/{:.2}/{:.1}/{}",
                t.name(),
                v[0],
                v[1] as f64 / v[0] as f64 / 1e6,
                v[2] as f64 / 1e6,
                v[3]
            ));
        }
    }
    out.join(" ")
}

/// When the work that signals a timeline's value ended on the card (ticks).
pub(crate) type Ends = HashMap<(Lane, u64), u64>;

/// The wait that a gap `g0..g1` ended by work with `waits` was for: the one
/// met last inside the gap. `None` when none was, as far as `ends` knows;
/// `Some((tag, false))` names a wait whose end is not on the timeline.
pub(crate) fn blame(waits: &[WaitOn], ends: &Ends, g0: u64, g1: u64) -> Option<(Tag, bool)> {
    let known = waits
        .iter()
        .filter_map(|w| Some((*ends.get(&(w.lane, w.value))?, w.tag)))
        .filter(|&(e, _)| e > g0 && e <= g1)
        .max_by_key(|&(e, _)| e);
    if let Some((_, tag)) = known {
        return Some((tag, true));
    }
    waits
        .iter()
        .find(|w| !ends.contains_key(&(w.lane, w.value)))
        .map(|w| (w.tag, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_wait_tags_index_their_own_counter() {
        for (i, t) in TAGS.iter().enumerate() {
            assert_eq!(*t as usize, i);
        }
    }

    #[test]
    fn vk_cpu_a_gap_is_blamed_on_the_wait_met_last_inside_it() {
        let w = |lane, value, tag| WaitOn { lane, value, tag };
        let waits = [
            w(Lane::Ring, 4, Tag::RingDma),
            w(Lane::Bind, 7, Tag::SparseRemap),
            w(Lane::Title(1), 9, Tag::AsyncCompute),
        ];
        let mut ends = Ends::new();
        ends.insert((Lane::Ring, 4), 120);
        ends.insert((Lane::Bind, 7), 900);
        ends.insert((Lane::Title(1), 9), 50);
        let got = blame(&waits, &ends, 100, 1000);
        assert_eq!(got, Some((Tag::SparseRemap, true)));
        // The bind landed before the gap began: the DMA did not.
        ends.insert((Lane::Bind, 7), 90);
        let got = blame(&waits, &ends, 100, 1000);
        assert_eq!(got, Some((Tag::RingDma, true)));
        // All met before the gap: no wait of ours.
        assert_eq!(blame(&waits, &ends, 500, 1000), None);
        // A wait that the timeline does not show is named as such.
        ends.remove(&(Lane::Bind, 7));
        let got = blame(&waits, &ends, 500, 1000);
        assert_eq!(got, Some((Tag::SparseRemap, false)));
    }

    #[test]
    fn vk_cpu_frame_waits_name_only_what_was_waited_for() {
        let mut f = FrameWaits::default();
        assert_eq!(f.text(), "bind_land_max=0.0");
        f.unmet[Tag::SparseMap as usize] = 2;
        f.unmet[Tag::RingDma as usize] = 1;
        f.bind_land_max_ns = 9_100_000;
        assert_eq!(f.text(), "sparse_map=2 ring_dma=1 bind_land_max=9.1");
    }
}
