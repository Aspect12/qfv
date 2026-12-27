//! Storage workers for reads that have waited too long
//! (`VICTORY_DSTORAGE_LATE`, on unless `0`; flips in-run by A/B lap).
//!
//! **Why.** The title streams in bursts of 2,000 to 4,000 reads, and to
//! inflate one takes about 0.3 s of a processor. The workers run below the
//! title's job threads (`super::below_normal`), which keep every processor
//! of a 6-core PC busy, so most of a burst waited for the moments in which
//! they leave one (12-23, 5600X, 1080p drive: 160-200 ms from Submit to the
//! start in the mean and 1-2 s for the last ones; 0.2-1 s in the mean and up
//! to 4.6 s after a jump of the camera), and cars, signs and lamps stood
//! there unfinished meanwhile. With all the workers at the title's level
//! (`VICTORY_DSTORAGE_PRIORITY=2`) the mean was 60 ms, but each burst took
//! four processors from the title at once, and p90 of the frames rose by
//! 2 ms.
//!
//! **What.** These workers run above the others and sleep until a read has waited for a while, each one longer than the one
//! before ([`LATE_MS`]). Then they run reads, in the scheduler's order like
//! the others, until none waits that long. So a long queue gets more
//! processors than a short one, and a read that comes alone never meets
//! them. They count against the bound on decodes
//! (`super::active_max`) but do not wait for it: the workers that fill the
//! bound may be the ones without a processor.
//!
//! **Their level** (`VICTORY_DSTORAGE_LATE_PRIO`, `1` unless set; an in-run
//! comparison flips between 1, on, and 2, off). Up to v0.4.1 it was that of
//! the title's job threads and of the threads that record its command lists
//! (`THREAD_PRIORITY_HIGHEST`, `2`): a burst was sure of a processor, and took
//! it from the recording that the frame waits for. One below, it goes before
//! all but those.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::{Lanes, Scheduler, prof, run};

/// How long after the title's Submit a read is late, for each worker. The
/// first one comes after about two frames, the second for the usual burst,
/// the others for a jump of the camera.
const LATE_MS: [u64; MOST] = [50, 200, 400, 800];
/// Workers at most.
const MOST: usize = 4;
/// The shortest sleep between two looks: also when a late read finds no room
/// in the staging buffer.
const AGAIN: Duration = Duration::from_millis(2);

/// Their level relative to the process's (`VICTORY_DSTORAGE_LATE_PRIO`).
const PRIO: &str = "VICTORY_DSTORAGE_LATE_PRIO";

/// [`PRIO`]'s reading: `THREAD_PRIORITY_NORMAL` to `THREAD_PRIORITY_HIGHEST`,
/// `THREAD_PRIORITY_ABOVE_NORMAL` unless it is one of them.
fn level_from(value: Option<&str>) -> i32 {
    match value.map(str::trim) {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    }
}

/// The workers' level now.
fn level() -> i32 {
    static ASKED: OnceLock<i32> = OnceLock::new();
    match victory_gpu::ab_switched(PRIO) {
        Some(on) => level_from(Some(if on { "1" } else { "2" })),
        None => *ASKED.get_or_init(|| level_from(std::env::var(PRIO).ok().as_deref())),
    }
}

/// Reads each worker ran since the 10 s line.
static TAKEN: [AtomicU64; MOST] = [const { AtomicU64::new(0) }; MOST];

/// How many reads each worker ran since the last call, as `a/b/c/d`, and the
/// workers' level.
pub(super) fn taken() -> String {
    let taken = TAKEN.each_ref().map(|t| t.swap(0, Relaxed).to_string());
    format!("{} late_prio={:+}", taken.join("/"), level())
}

/// Starts them: as many as may decode at once.
pub(super) fn start(scheduler: &'static Scheduler) {
    use victory_mem::cpu::{Pool, threads};
    let n = match threads(Pool::DstorageActiveMax) {
        0 => MOST,
        n => n.min(MOST),
    };
    for i in 0..n {
        if let Err(e) = std::thread::Builder::new()
            .name(format!("dstorage late {i}"))
            .spawn(move || work(scheduler, i))
        {
            tracing::warn!("dstorage: no worker {i} for late reads: {e}");
        }
    }
}

/// How long until a read submitted at `oldest` is `late`, at `now`: zero if
/// it is, and half of `late` if none waits (no Submit has to wake these
/// workers).
fn left(oldest: Option<Instant>, now: Instant, late: Duration) -> Duration {
    oldest.map_or(late / 2, |at| {
        late.saturating_sub(now.saturating_duration_since(at))
    })
}

impl Lanes {
    /// When the read that waits longest was submitted.
    fn oldest(&self) -> Option<Instant> {
        self.lanes
            .values()
            .filter_map(|l| l.read_at.front().copied())
            .min()
    }
}

/// The calling worker at `level`.
fn set_level(level: i32) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        // SAFETY: a plain call on our own thread's pseudo-handle.
        unsafe { SetThreadPriority(GetCurrentThread(), level) };
    }
    #[cfg(not(windows))]
    let _ = level;
}

/// Worker `i`.
fn work(scheduler: &'static Scheduler, i: usize) {
    let mut at = None;
    prof::worker();
    let late = Duration::from_millis(LATE_MS[i]);
    loop {
        // (Before the lock, which raises the thread while it is held.)
        let want = level();
        if at != Some(want) {
            set_level(want);
            at = Some(want);
        }
        let mut lanes = scheduler.lock();
        let mut wait = late / 2;
        while victory_gpu::dstorage_late() {
            wait = left(lanes.oldest(), Instant::now(), late);
            if !wait.is_zero() {
                break;
            }
            let Some(job) = lanes.start() else {
                break;
            };
            TAKEN[i].fetch_add(1, Relaxed);
            lanes = run(scheduler, lanes, job);
        }
        drop(lanes);
        std::thread::sleep(wait.clamp(AGAIN, late / 2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_level_is_below_the_recording_threads_unless_asked() {
        for (value, level) in [
            (None, 1),
            (Some(""), 1),
            (Some("1"), 1),
            (Some(" 2 "), 2),
            (Some("0"), 0),
            (Some("15"), 1),
        ] {
            assert_eq!(level_from(value), level, "{value:?}");
        }
    }

    #[test]
    fn a_read_is_late_after_its_workers_time() {
        let now = Instant::now();
        let ms = Duration::from_millis;
        let ago = |t| Some(now - ms(t));
        assert_eq!(left(None, now, ms(50)), ms(25));
        assert_eq!(left(ago(0), now, ms(50)), ms(50));
        assert_eq!(left(ago(20), now, ms(50)), ms(30));
        assert_eq!(left(ago(50), now, ms(50)), Duration::ZERO);
        assert_eq!(left(ago(50), now, ms(200)), ms(150));
        assert_eq!(left(ago(5000), now, ms(800)), Duration::ZERO);
    }
}
