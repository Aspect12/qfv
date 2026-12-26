//! `VICTORY_VK_RECLAIM_SLICE_US` (default `0`: no limit): the most time a
//! frame's releases give to taking cold pages.
//!
//! **Why.** A kept scan's pages go a chunk at a time with a release that
//! remaps anyway (`release::reclaim_chunk`), but a frame has ten releases and
//! in a drive most of them remap. So one frame took up to ten chunks: ten
//! times the checks, `VirtualProtect`s and zero binds, all on
//! `vk-pipe-submit`.
//!
//! **Why it is off.** At 1000 the reclaim fell behind a drive (drive-heavy at
//! 4K, 12-26: runs 2867 and, without the limit, 2868). The free list ran dry, so
//! the releases made 366 new blocks (43 without it) and the pool peaked at
//! 4.3 GB (3.7). It saved no time: 1.1 s of reclaim in three minutes against
//! 1.0. What had cost 3.2 s was the scan, which has its own thread now
//! ([`scan`](super::scan)).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Pages between two looks at the clock.
pub(super) const PIECE: usize = 32;

/// A frame's time, `None` for no limit. Tests of a release have none: their
/// frames are not one run's, and the pages must not hang on the clock.
pub(super) fn limit() -> Option<Duration> {
    if cfg!(test) {
        return None;
    }
    static L: OnceLock<Option<Duration>> = OnceLock::new();
    *L.get_or_init(|| parse(std::env::var("VICTORY_VK_RECLAIM_SLICE_US").ok().as_deref()))
}

fn parse(v: Option<&str>) -> Option<Duration> {
    let us = match v.map(str::trim) {
        Some("off") => 0,
        v => v.and_then(|v| v.parse().ok()).unwrap_or(0),
    };
    (us > 0).then_some(Duration::from_micros(us))
}

/// The card's fill, per mille of its budget, from which no frame's pages are
/// limited: just under the reclaim's high mark (90 %).
const TIGHT_PERMILLE: u64 = 880;

/// Whether the reclaim must keep up, whatever its pages cost a frame: the pool
/// has less than `reserve` bytes free (`pool_free`) or the card is nearly full.
pub(super) fn tight(pool_free: u64, reserve: u64, fill: Option<u64>) -> bool {
    pool_free < reserve || fill.is_some_and(|f| f >= TIGHT_PERMILLE)
}

/// `VICTORY_VK_RECLAIM_FRAME_PAGES` (default 128, 8 MiB; `0` / `off`: a chunk a
/// release): how many of its `have` cold pages a release of `frame` may take,
/// `chunk` at most. A frame has ten releases, and ten chunks were 1,280 pages:
/// their protects, their zero binds, and as many backings that come back at one
/// epoch. A larger chunk is a frame's whole share.
///
/// Not while the pool is `tight` ([`tight`]): then the pages are needed. Run 2888
/// had the limit there too (twice it with the list nearly dry). The free list was
/// mostly under 50 MB, so the releases made new blocks instead, and the pool
/// went from 3.3 GB to 5.1.
pub(super) fn frame_pages(frame: u32, chunk: usize, tight: bool, have: usize) -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    static TAKEN: Pages = Pages::new();
    let cap = *CAP.get_or_init(|| {
        parse_pages(
            std::env::var("VICTORY_VK_RECLAIM_FRAME_PAGES")
                .ok()
                .as_deref(),
        )
    });
    let n = chunk.min(have);
    // Tests of a release: as `limit`.
    if cap == 0 || cfg!(test) {
        return n;
    }
    TAKEN.pages(frame, cap.max(chunk), tight, n)
}

fn parse_pages(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some("off") => 0,
        v => v.and_then(|v| v.parse().ok()).unwrap_or(128).min(1 << 20),
    }
}

/// The pages one frame has taken.
struct Pages {
    /// `frame + 1` (0: none yet), and the pages taken in it.
    frame: AtomicU64,
    n: AtomicU64,
}

impl Pages {
    const fn new() -> Pages {
        Pages {
            frame: AtomicU64::new(0),
            n: AtomicU64::new(0),
        }
    }

    /// [`frame_pages`] for a cap.
    fn pages(&self, frame: u32, cap: usize, tight: bool, want: usize) -> usize {
        // (Those count too, for the frame's next release once it has enough.)
        self.take(frame, if tight { usize::MAX } else { cap }, want)
    }

    /// Up to `want` of what `frame` has left of `cap`. (Releases are one at a
    /// time: the submitter's lock.)
    fn take(&self, frame: u32, cap: usize, want: usize) -> usize {
        let at = self.frame.load(Relaxed);
        if at == 0 || frame.wrapping_sub((at - 1) as u32) as i32 > 0 {
            self.frame.store(u64::from(frame) + 1, Relaxed);
            self.n.store(0, Relaxed);
        }
        let n = want.min(cap.saturating_sub(self.n.load(Relaxed) as usize));
        self.n.fetch_add(n as u64, Relaxed);
        n
    }
}

/// The time one frame has spent.
pub(super) struct Spent {
    /// `frame + 1` (0: none yet), and the ns spent in it.
    frame: AtomicU64,
    ns: AtomicU64,
}

/// The process's.
pub(super) static SPENT: Spent = Spent::new();

impl Spent {
    pub(super) const fn new() -> Spent {
        Spent {
            frame: AtomicU64::new(0),
            ns: AtomicU64::new(0),
        }
    }

    /// What `frame` has left of `limit`.
    fn left(&self, frame: u32, limit: Duration) -> Duration {
        let at = self.frame.load(Relaxed);
        // A release of the frame before may still come: it has what this one
        // left.
        if at == 0 || frame.wrapping_sub((at - 1) as u32) as i32 > 0 {
            self.frame.store(u64::from(frame) + 1, Relaxed);
            self.ns.store(0, Relaxed);
        }
        limit.saturating_sub(Duration::from_nanos(self.ns.load(Relaxed)))
    }

    /// Calls `piece` with up to `n` items in all, [`PIECE`] at a time, until
    /// `frame`'s time is up. `urgent`: one piece goes even without any left.
    /// Returns how many items went.
    pub(super) fn run(
        &self,
        frame: u32,
        limit: Option<Duration>,
        urgent: bool,
        n: usize,
        mut piece: impl FnMut(usize),
    ) -> usize {
        let Some(limit) = limit else {
            piece(n);
            return n;
        };
        let left = self.left(frame, limit);
        let t0 = Instant::now();
        let mut done = 0;
        while done < n && (t0.elapsed() < left || (urgent && done == 0)) {
            let k = PIECE.min(n - done);
            piece(k);
            done += k;
        }
        self.ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_reclaim_slice_values() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("x")), None);
        assert_eq!(parse(Some(" 250 ")), Some(Duration::from_micros(250)));
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("off")), None);
    }

    #[test]
    fn vk_cpu_reclaim_pages_are_a_frames_not_a_releases() {
        assert_eq!(parse_pages(None), 128);
        assert_eq!(parse_pages(Some("0")), 0);
        assert_eq!(parse_pages(Some("off")), 0);
        assert_eq!(parse_pages(Some(" 64 ")), 64);
        let p = Pages::new();
        assert_eq!(p.take(0, 128, 100), 100);
        assert_eq!(p.take(0, 128, 100), 28);
        assert_eq!(p.take(0, 128, 100), 0);
        // The free list falls short in the same frame: all that is asked for.
        assert_eq!(p.pages(0, 128, true, 1000), 1000);
        assert_eq!(p.pages(0, 128, false, 5), 0, "and enough again");
        assert_eq!(p.take(1, 128, 128), 128, "the next frame");
        assert_eq!(p.take(0, 128, 128), 0, "a late release");
        assert_eq!(p.take(2, 128, 5), 5);
    }

    #[test]
    fn vk_cpu_reclaim_pages_have_no_limit_while_the_pool_is_short() {
        const MB: u64 = 1 << 20;
        assert!(tight(127 * MB, 128 * MB, None));
        assert!(!tight(128 * MB, 128 * MB, None));
        assert!(!tight(200 * MB, 128 * MB, Some(879)));
        assert!(tight(200 * MB, 128 * MB, Some(880)));
    }

    #[test]
    fn vk_cpu_reclaim_slice_is_a_frames_not_a_releases() {
        let s = Spent::new();
        let limit = Some(Duration::from_millis(4));
        let slow = |_: usize| std::thread::sleep(Duration::from_millis(5));
        // One piece uses the frame's time up; its next releases get none.
        assert_eq!(s.run(1, limit, false, 128, slow), PIECE);
        assert_eq!(s.run(1, limit, false, 128, slow), 0);
        // With the free list nearly dry, a piece a release goes all the same.
        assert_eq!(s.run(1, limit, true, 128, slow), PIECE);
        assert_eq!(s.run(1, limit, true, 5, slow), 5);
        assert_eq!(s.run(0, limit, false, 128, slow), 0, "a late release");
        // The next frame starts afresh, and quick pieces all go.
        let mut got = Vec::new();
        let hour = Some(Duration::from_secs(3600));
        assert_eq!(s.run(2, hour, false, 70, |k| got.push(k)), 70);
        assert_eq!(got, [32, 32, 6]);
        // No limit: the chunk in one piece.
        got.clear();
        assert_eq!(s.run(2, None, false, 128, |k| got.push(k)), 128);
        assert_eq!(got, [128]);
    }
}
