//! Counters of the recorder that every barrier, pass and wait adds to.
//!
//! Three or four threads record at a time. A counter that all of them add to
//! moves its cache line from core to core at each add, and a barrier adds to
//! three to six that lie side by side. [`Tally`] keeps a set of the counters for
//! each of [`PARTS`] threads, on lines of its own; the 10 s lines add the sets
//! up. `VICTORY_VK_REC_TALLY=0`: one set for all, as before.

use std::ops::Index;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const PARTS: usize = 16;

#[repr(align(64))]
struct Part<const N: usize>([AtomicU64; N]);

/// `N` counters. Indexing gives the calling thread's own, to add to.
pub(crate) struct Tally<const N: usize>([Part<N>; PARTS]);

impl<const N: usize> Tally<N> {
    pub(crate) const fn new() -> Self {
        Tally([const { Part([const { AtomicU64::new(0) }; N]) }; PARTS])
    }

    /// The sums since the last take.
    pub(crate) fn take(&self) -> [u64; N] {
        std::array::from_fn(|i| self.0.iter().map(|p| p.0[i].swap(0, Relaxed)).sum())
    }
}

impl<const N: usize> Index<usize> for Tally<N> {
    type Output = AtomicU64;
    #[inline]
    fn index(&self, i: usize) -> &AtomicU64 {
        &self.0[part()].0[i]
    }
}

#[inline]
fn part() -> usize {
    std::thread_local! {
        static PART: usize = {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            static ON: OnceLock<bool> = OnceLock::new();
            let on = *ON.get_or_init(|| {
                std::env::var("VICTORY_VK_REC_TALLY").map_or(true, |v| v.trim() != "0")
            });
            if on { NEXT.fetch_add(1, Relaxed) % PARTS } else { 0 }
        };
    }
    #[cfg(test)]
    if tests::ONE.load(Relaxed) {
        return 0;
    }
    PART.try_with(|p| *p).unwrap_or(0)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    /// One set for all threads (the bench's "before").
    pub(crate) static ONE: AtomicBool = AtomicBool::new(false);

    #[test]
    fn vk_cpu_a_take_has_every_threads_adds_once() {
        static T: Tally<3> = Tally::new();
        std::thread::scope(|s| {
            for _ in 0..20 {
                s.spawn(|| {
                    for i in 0..300 {
                        T[i % 3].fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(T.take(), [2000; 3]);
        assert_eq!(T.take(), [0; 3]);
    }
}
