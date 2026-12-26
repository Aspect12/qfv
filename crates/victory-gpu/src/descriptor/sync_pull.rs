//! Pages of a shared list taken one at a time, and the wait for the threads
//! that still have one.
//!
//! ("Pages" are the pieces that [`super::piece`] cuts.) A parallel sync's thread
//! took a chunk of them at once (`vkdesc::sync_chunk`, 4), so that one
//! write-combined batch covers several. The other threads could not have the rest
//! of a chunk: when a `vk-heap-sync` thread met one that takes long, or lost its
//! processor, the submitting thread found the list spent and waited for all four.
//! Now a thread's batch still covers a chunk's number of them, but each is claimed
//! only when it is begun (`VICTORY_VK_SYNC_PULL`, on; `=0` off): what a thread can
//! hold up is the one it is in.
//!
//! The wait for that one is a short one as a rule, and a sleep costs more than
//! it: the submitting thread looks for `VICTORY_VK_SYNC_TAIL_SPIN_US` (30; `0`:
//! not at all) before it sleeps.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::{BG_SYNC, BgBatch, SyncPage, sync_pages, sync_pages_from};

fn on() -> bool {
    #[cfg(test)]
    if tests::OFF.load(Ordering::Relaxed) {
        return false;
    }
    crate::toggled!("VICTORY_VK_SYNC_PULL", on)
}

/// Syncs the pages of `pages` that `cursor` has not handed out, in batches of
/// `chunk`, beside other threads that do the same. How many it did.
pub(super) fn drain(pages: &[SyncPage], cursor: &AtomicUsize, chunk: usize) -> u64 {
    let chunk = chunk.max(1);
    let mut done = 0;
    if !on() {
        loop {
            let lo = cursor.fetch_add(chunk, Ordering::Relaxed);
            if lo >= pages.len() {
                return done;
            }
            let hi = (lo + chunk).min(pages.len());
            sync_pages(&pages[lo..hi]);
            done += (hi - lo) as u64;
        }
    }
    loop {
        let mut room = chunk;
        let n = sync_pages_from(&mut || {
            room = room.checked_sub(1)?;
            pages.get(cursor.fetch_add(1, Ordering::Relaxed))
        });
        done += n;
        if n < chunk as u64 {
            return done;
        }
    }
}

fn spin_for() -> Duration {
    static US: OnceLock<u64> = OnceLock::new();
    Duration::from_micros(*US.get_or_init(|| {
        std::env::var("VICTORY_VK_SYNC_TAIL_SPIN_US")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(30)
            .min(1000)
    }))
}

/// Waits until no thread is inside `b`, whose cursor is spent, and lets go of it.
pub(super) fn wait_and_drop(b: &std::sync::Arc<BgBatch>) {
    let inside = || b.active.load(Ordering::Acquire) > 0;
    let (from, most) = (Instant::now(), spin_for());
    while inside() && from.elapsed() < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
    let mut st = BG_SYNC.state.lock().unwrap_or_else(|e| e.into_inner());
    while inside() {
        st = BG_SYNC.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
    if st
        .batch
        .as_ref()
        .is_some_and(|cur| std::sync::Arc::ptr_eq(cur, b))
    {
        st.batch = None;
    }
}

/// Pages of a take from which on the next one follows sooner.
const BURST: usize = 64;

/// How long the background waits after it began a take of `pages` pages until
/// it asks the ring's write watch again: `floor`, or a quarter of it after a
/// burst (`VICTORY_VK_SYNC_BG_EAGER`, on; `=0` off). While the title streams it
/// goes on writing at that pace, and what is written between the last take and
/// a flush is the submitting thread's.
pub(super) fn next_take_after(floor: Duration, pages: usize) -> Duration {
    if pages >= BURST && crate::toggled!("VICTORY_VK_SYNC_BG_EAGER", on) {
        floor / 4
    } else {
        floor
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;

    /// The switch off (a test's A/B).
    pub(crate) static OFF: AtomicBool = AtomicBool::new(false);
    /// `VICTORY_VK_SYNC_PIECE_KB` for a test (0: as the environment says).
    pub(crate) static PIECE_KB: AtomicUsize = AtomicUsize::new(0);

    std::thread_local! {
        /// How long this thread is held up in each page it syncs.
        static HELD_UP: std::cell::Cell<Duration> = const { std::cell::Cell::new(Duration::ZERO) };
    }

    pub(crate) fn held_up() {
        let by = HELD_UP.get();
        if !by.is_zero() {
            std::thread::sleep(by);
        }
    }

    /// The pages of `[from, to)` of the heap at `at` (`[start, end)`).
    fn pages_of((at, start, end): (usize, u64, u64), (from, to): (u64, u64)) -> Vec<SyncPage> {
        let mut work = Vec::new();
        let kind = crate::vram_home::DESC_PAGE;
        super::super::push_sync_pages(
            &mut work,
            at,
            start,
            end,
            32,
            from as usize,
            to as usize,
            kind,
        );
        work
    }

    /// Syncs `[from, to)` of a heap as the submitting thread does its own pages,
    /// on up to `threads` threads. The time it took.
    pub(crate) fn sync_range(
        heap: (usize, u64, u64),
        range: (u64, u64),
        threads: usize,
    ) -> Duration {
        let t = Instant::now();
        let work = pages_of(heap, range);
        super::super::sync_own_pages(&work, threads, 0);
        t.elapsed()
    }

    /// A background thread is held up for `by` in each page it syncs of
    /// `[from, to)`, and the calling thread helps with the rest. How long it
    /// then waits for that thread.
    pub(crate) fn tail_behind(
        heap: (usize, u64, u64),
        range: (u64, u64),
        by: Duration,
    ) -> Duration {
        let batch = std::sync::Arc::new(BgBatch {
            pages: pages_of(heap, range),
            cursor: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
            call: None,
        });
        std::thread::scope(|s| {
            s.spawn(|| {
                HELD_UP.set(by);
                super::super::drain_bg_batch_held(&batch, true);
            });
            // It is in its first page.
            while batch.cursor.load(Ordering::Acquire) == 0 {
                std::thread::yield_now();
            }
            super::super::drain_bg_batch_held(&batch, false);
            let t = Instant::now();
            wait_and_drop(&batch);
            let waited = t.elapsed();
            assert_eq!(batch.active.load(Ordering::Acquire), 0);
            waited
        })
    }

    #[test]
    fn a_burst_brings_the_next_take_forward() {
        let floor = Duration::from_micros(1000);
        assert_eq!(next_take_after(floor, 0), floor);
        assert_eq!(next_take_after(floor, BURST - 1), floor);
        assert_eq!(next_take_after(floor, BURST), floor / 4);
    }
}
