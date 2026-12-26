//! Where a long descriptor sync spent its time: one log line for each sync of
//! [`SLOW`] or more, with its parts on the submitting thread, how much of it the
//! thread had a processor, and the longest wait of any of its threads for a
//! shard of the reverse map.
//!
//! The parts are taken at the clock reads that the 10 s lines already make. Beside
//! them: how many pieces of the heaps the sync's threads did
//! ([`super::piece`]), the records in them and how many had changed, and the
//! longest that one piece took on any thread. Many pieces are a burst of the
//! title's; one long piece is a thread that waited inside it. `mine=9/41`: the
//! submitting thread did 9 of the 41 pieces itself; all of a large burst means
//! that no helper came in time.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// A sync takes 0.2 ms as a rule.
const SLOW: Duration = Duration::from_millis(2);
/// Lines a run.
const LINES: u64 = 500;

/// The parts of a sync on the submitting thread.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum Part {
    /// Late unpins and the static slots that have rested.
    Ticks,
    /// Waiting for the background's take of the ring.
    Taking,
    /// Waiting for the sync's lock and the heap list.
    Locks,
    /// The engine's CPU watch, and the ring's write watch.
    CpuWatch,
    Ring,
    /// Helping with the background's batch.
    Help,
    /// Waiting for the background's last pages.
    Tail,
    /// Its own pages, with the wait for the helpers that joined.
    Pages,
}
const NAMES: [&str; 8] = [
    "ticks",
    "taking",
    "locks",
    "cpu_watch",
    "ring",
    "help",
    "tail",
    "pages",
];

thread_local! {
    static PARTS: Cell<[u64; NAMES.len()]> = const { Cell::new([0; NAMES.len()]) };
    /// Pieces that this thread has done, ever.
    static MINE: Cell<u64> = const { Cell::new(0) };
}

/// The longest wait for a shard since the last sync began, on any thread.
static SHARD_WAIT_NS: AtomicU64 = AtomicU64::new(0);
/// Since the last sync began, on any thread: pieces done, their records, the
/// changed ones, and the longest piece (ns).
static DONE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SAID: AtomicU64 = AtomicU64::new(0);

/// `ns` of the calling thread's sync went to `part`.
pub(super) fn note(part: Part, ns: u64) {
    PARTS.with(|p| {
        let mut v = p.get();
        v[part as usize] += ns;
        p.set(v);
    });
}

/// A thread waited since `from` for a shard of the reverse map.
pub(crate) fn shard_waited(from: Instant) {
    SHARD_WAIT_NS.fetch_max(from.elapsed().as_nanos() as u64, Relaxed);
}

/// A thread did `pieces` pieces of `records` records, `changed` of them changed,
/// the longest piece in `longest` ns.
pub(super) fn pieces_done(pieces: u64, records: u64, changed: u64, longest: u64) {
    MINE.set(MINE.get() + pieces);
    DONE[0].fetch_add(pieces, Relaxed);
    DONE[1].fetch_add(records, Relaxed);
    DONE[2].fetch_add(changed, Relaxed);
    if DONE[3].load(Relaxed) < longest {
        DONE[3].fetch_max(longest, Relaxed);
    }
}

/// A sync under way on the calling thread; it says its line when dropped.
pub(super) struct Sync {
    from: Instant,
    /// The thread's cycles and the clock they are counted by.
    cycles: u64,
    ticks: u64,
    joined_ns: u64,
    /// The thread's [`MINE`] then.
    mine: u64,
}

impl Sync {
    pub(super) fn begin() -> Sync {
        PARTS.with(|p| p.set([0; NAMES.len()]));
        SHARD_WAIT_NS.store(0, Relaxed);
        DONE.iter().for_each(|d| d.store(0, Relaxed));
        Sync {
            from: Instant::now(),
            cycles: crate::sync_join::thread_cycles(),
            ticks: tsc(),
            joined_ns: crate::sync_join::waited_ns(),
            mine: MINE.get(),
        }
    }
}

impl Drop for Sync {
    fn drop(&mut self) {
        let took = self.from.elapsed();
        if took < SLOW {
            return;
        }
        let ran = crate::sync_join::thread_cycles().saturating_sub(self.cycles);
        let ticks = tsc().saturating_sub(self.ticks).max(1);
        let n = SAID.fetch_add(1, Relaxed);
        if n < LINES {
            tracing::info!(
                "vk sync_heaps slow: {}",
                line(
                    took,
                    ran as f64 / ticks as f64,
                    &PARTS.with(Cell::get),
                    crate::sync_join::waited_ns().saturating_sub(self.joined_ns),
                    SHARD_WAIT_NS.load(Relaxed),
                    MINE.get() - self.mine,
                    DONE.each_ref().map(|d| d.load(Relaxed)),
                )
            );
        }
    }
}

fn line(
    took: Duration,
    ran: f64,
    parts: &[u64],
    joined_ns: u64,
    shard_ns: u64,
    mine: u64,
    [pieces, records, changed, longest]: [u64; 4],
) -> String {
    let ms = |ns: u64| ns as f64 / 1e6;
    let mut out = format!(
        "{:.2} ms, on a processor {:.0}% of it:",
        took.as_secs_f64() * 1e3,
        ran.min(1.0) * 100.0
    );
    for (name, &ns) in NAMES.iter().zip(parts).filter(|p| ms(*p.1) >= 0.05) {
        out += &format!(" {name}={:.2}", ms(ns));
    }
    out + &format!(
        " (waited for joined helpers {:.2}, longest for a shard {:.2}; \
         mine={mine}/{pieces} pieces, {changed} of {records} records changed, longest piece {:.2})",
        ms(joined_ns),
        ms(shard_ns),
        ms(longest)
    )
}

fn tsc() -> u64 {
    // SAFETY: every x86-64 processor has the instruction.
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slow_sync_names_its_parts() {
        let mut parts = [0u64; NAMES.len()];
        parts[Part::Ticks as usize] = 6_100_000;
        parts[Part::Ring as usize] = 40_000;
        parts[Part::Pages as usize] = 150_000;
        assert_eq!(
            line(
                Duration::from_micros(6400),
                0.012,
                &parts,
                90_000,
                0,
                120,
                [310, 79_360, 9_000, 2_400_000]
            ),
            "6.40 ms, on a processor 1% of it: ticks=6.10 pages=0.15 \
             (waited for joined helpers 0.09, longest for a shard 0.00; \
             mine=120/310 pieces, 9000 of 79360 records changed, longest piece 2.40)"
        );
    }

    #[test]
    fn a_threads_own_pieces_are_told_from_the_helpers() {
        let before = MINE.get();
        std::thread::scope(|s| {
            s.spawn(|| pieces_done(7, 1792, 0, 5));
        });
        assert_eq!(MINE.get(), before, "another thread's");
        pieces_done(3, 768, 0, 5);
        assert_eq!(MINE.get() - before, 3);
    }

    #[test]
    fn parts_add_up_until_the_next_sync() {
        let sync = Sync::begin();
        note(Part::Locks, 5);
        note(Part::Locks, 7);
        assert_eq!(PARTS.with(Cell::get)[Part::Locks as usize], 12);
        drop(sync);
        drop(Sync::begin());
        assert_eq!(PARTS.with(Cell::get), [0; NAMES.len()]);
    }
}
