//! Fewer wakes of `vk-submit-watch` (`VICTORY_VK_WATCH_COALESCE`, on; `=0`:
//! one for every value the card completes).
//!
//! **Why.** Run 2971: the watcher, above every title thread, was woken some 43
//! times a frame, and took a processor from a recording thread 7.7 times.
//! Most values end a list that no thread sleeps on.
//!
//! **What.** With nothing held, it sleeps on each queue until the next value
//! that carries a store to a title fence, or the last one given to the queue
//! ([`Wakes::target`]). So whoever sleeps on a fence is woken as before, and a
//! queue that runs dry is seen as before. It sleeps on dry queues too, whose
//! first new value used to be seen only once another queue moved.
//!
//! **Held work** needs each value. The watcher says under the submitter's lock
//! that it sleeps past some ([`Wakes::sleep_past`]), and a pump that leaves
//! work held wakes it through a timeline of its own ([`Wakes::held`]).
//!
//! **A sampled window** of the card's executing time (`submit_busy`, some 3
//! frames in 32) is timed by the watcher's looks: every value counts in it.
//!
//! **What comes later.** Only what no thread waits for: closures behind an
//! epoch (they free things, or hand a landing to a worker), staging pieces, the
//! stamps. More of it gathers for a look, so it goes behind the waiters, not
//! ahead of them as with the switch off. [`MOST`] bounds the wait. Whoever decides by
//! the completed values (a pump, a hold) asks the timelines first.
//!
//! An earlier rewrite of the whole loop to the same end (`f8c7be13`,
//! `VICTORY_VK_WATCH_LEAN`) was left out of 0.4.1, suspected of a worse p99. It
//! was never measured alone. Here the loop, its locks and its order stay.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use ash::vk;

use super::{Timeline, lock};
use crate::device::Device;

/// The longest sleep with work on the card and values passed over.
pub(super) const MOST: Duration = Duration::from_millis(4);

fn env_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_WATCH_COALESCE")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// Tests: 1 off, 2 on, for submitters made after; 0: the environment's.
#[cfg(test)]
pub(super) static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn on() -> bool {
    #[cfg(test)]
    match FORCE.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    env_on()
}

/// The watcher's looks since the last line, and those that found no value
/// moved.
static LOOKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn looked(moved: bool) {
    LOOKS[0].fetch_add(1, Ordering::Relaxed);
    LOOKS[1].fetch_add(u64::from(!moved), Ordering::Relaxed);
}

/// All looks so far, for the tests (nothing prints the line there).
#[cfg(test)]
pub(super) fn looks() -> u64 {
    LOOKS[0].load(Ordering::Relaxed)
}

/// The 10 s submit line's part (zeroes it).
pub(super) fn report() -> String {
    let [n, still] = LOOKS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    format!("coalesce={} looks={n} unmoved={still}", env_on())
}

pub(super) struct Wakes {
    /// Per queue: the values that store to a title fence, in order, each noted
    /// before Vulkan has it. A leaf lock.
    fences: Mutex<[VecDeque<u64>; 3]>,
    /// The watcher sleeps past values. Written under the submitter's lock.
    past: AtomicBool,
    /// The last value signalled on `bell`. Under the submitter's lock.
    rung: AtomicU64,
    /// `None`: the switch is off.
    bell: Option<Timeline>,
}

impl Wakes {
    pub(super) fn new(dev: &Device) -> Wakes {
        Wakes::with(on().then(|| Timeline::new(dev).ok()).flatten())
    }

    fn with(bell: Option<Timeline>) -> Wakes {
        Wakes {
            fences: Mutex::default(),
            past: AtomicBool::new(false),
            rung: AtomicU64::new(0),
            bell,
        }
    }

    pub(super) fn on(&self) -> bool {
        self.bell.is_some()
    }

    /// `values` of queue `qi` store to title fences; Vulkan gets them next.
    pub(super) fn note(&self, qi: usize, values: impl Iterator<Item = u64>) {
        if self.on() {
            lock(&self.fences)[qi].extend(values);
        }
    }

    /// The value to sleep for on queue `qi`, with `sent` given to Vulkan and
    /// `done` completed. (One noted and not given yet lies past `sent`.)
    pub(super) fn target(&self, qi: usize, sent: u64, done: u64) -> u64 {
        let mut all = lock(&self.fences);
        let q = &mut all[qi];
        while q.front().is_some_and(|v| *v <= done) {
            q.pop_front();
        }
        let last = sent.max(done + 1);
        q.front().map_or(last, |v| last.min(*v))
    }

    /// Under the submitter's lock: whether the watcher's next sleep goes past
    /// values, or ends at `each` one. The semaphore that ends it and its value, if so.
    pub(super) fn sleep_past(&self, each: bool) -> Option<(vk::Semaphore, u64)> {
        let bell = self.bell.as_ref().filter(|_| !each);
        self.past.store(bell.is_some(), Ordering::Relaxed);
        bell.map(|b| (b.semaphore, self.rung.load(Ordering::Relaxed) + 1))
    }

    /// Under the submitter's lock: a pump left work held.
    pub(super) fn held(&self, dev: &Device) {
        let Some(b) = &self.bell else { return };
        if !self.past.swap(false, Ordering::Relaxed) {
            return;
        }
        let value = self.rung.fetch_add(1, Ordering::Relaxed) + 1;
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(b.semaphore)
            .value(value);
        // SAFETY: our semaphore, whose values grow under the caller's lock. (A
        // failure is the device's loss, which the watcher finds.)
        let _ = unsafe { dev.device.signal_semaphore(&info) };
    }

    /// Every queue idle, the watcher gone.
    pub(super) fn destroy(&self, dev: &Device) {
        if let Some(b) = &self.bell {
            // SAFETY: ours; nothing waits for it any more.
            unsafe { dev.device.destroy_semaphore(b.semaphore, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (No call is made with the handle.)
    fn wakes() -> Wakes {
        let semaphore = vk::Semaphore::null();
        Wakes::with(Some(Timeline { semaphore }))
    }

    #[test]
    fn vk_cpu_the_watcher_sleeps_for_fences_and_dry_queues_not_for_lists() {
        let w = wakes();
        w.note(0, [41, 62].into_iter());
        w.note(1, [5].into_iter());
        for (sent, done, sleeps_for) in [
            // The fence is noted, not given yet.
            (30, 0, 30),
            (63, 0, 41),
            (63, 40, 41),
            (63, 41, 62),
            (63, 62, 63),
            // Dry: whatever comes next.
            (63, 63, 64),
        ] {
            assert_eq!(w.target(0, sent, done), sleeps_for, "{sent} {done}");
        }
        assert_eq!(w.target(1, 9, 4), 5, "each queue by itself");
        assert_eq!(w.target(2, 0, 0), 1);
    }

    /// Against a model: no sleep ever goes past a fence or the end of what is
    /// given, whatever the watcher missed between two looks.
    #[test]
    fn vk_cpu_no_sleep_goes_past_a_fence() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut roll = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let w = wakes();
        let (mut sent, mut done) = (0u64, 0u64);
        let mut fences = std::collections::BTreeSet::new();
        for _ in 0..20_000 {
            let new: Vec<u64> = (sent + 1..=sent + roll(6)).collect();
            let marks: Vec<u64> = new.iter().copied().filter(|_| roll(4) == 0).collect();
            fences.extend(&marks);
            w.note(0, marks.into_iter());
            sent += new.len() as u64;
            done += roll(sent - done + 1);
            let next = fences.range(done + 1..).next().copied();
            let want = next.unwrap_or(sent.max(done + 1));
            assert_eq!(w.target(0, sent, done), want);
        }
    }

    #[test]
    fn vk_cpu_held_work_is_never_slept_past() {
        let w = wakes();
        assert_eq!(w.sleep_past(true), None);
        assert!(!w.past.load(Ordering::Relaxed));
        assert_eq!(w.sleep_past(false), Some((vk::Semaphore::null(), 1)));
        assert!(w.past.load(Ordering::Relaxed));
        let off = Wakes::with(None);
        off.note(0, [3].into_iter());
        assert_eq!(off.sleep_past(false), None);
        assert!(lock(&off.fences)[0].is_empty(), "nothing gathers when off");
    }
}
