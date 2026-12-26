//! The next flip's image, got without holding up the flips before it.
//!
//! `vkAcquireNextImageKHR` and `vkQueuePresentKHR` must not run at once on one
//! swapchain, so both are called under the submitter's `swapchain` lock, the
//! first on `vk-pipe-submit`, the second on `vk-present`. Two stalls came of
//! that, and `vk-pipe-submit` passes each on to all the title has queued
//! behind the flip.
//!
//! - **An acquire that kept the lock while it waited** (up to 2 s in one
//!   call). The presentation engine lets an image go when a later one takes
//!   its place, and with a frame-rate cap the flip before is often still on
//!   `vk-present`, waiting for that very lock. Neither moved until the engine
//!   gave an image back of its own accord, and the next flip met the same: a
//!   30 fps cap had four frames in a row with 81 to 84 ms in the acquire, the
//!   card busy for 25. [`acquire_sliced`] waits with the lock given up.
//! - **A present that keeps the lock while the driver blocks in it** (14 to
//!   92 ms, `submit::present_wait_before_khr`). The next flip needs the lock
//!   to acquire, so it waited for that call to return. [`Swapchain::spare`]
//!   is an image acquired one flip early, while the lock is free: a flip that
//!   has it needs no lock at all and leaves the present where it is.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::*;

/// `VICTORY_VK_ACQUIRE_SLICE` (on; `=0` off: one call, the lock held through
/// its wait).
pub(crate) fn sliced() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_ACQUIRE_SLICE").map_or(true, |v| v.trim() != "0"))
}

/// `VICTORY_VK_SPARE_IMAGE` (on; `=0` off: every flip acquires its own).
pub(crate) fn spare_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SPARE_IMAGE").map_or(true, |v| v.trim() != "0"))
}

/// The longest one call waits in the driver when no present wants the lock,
/// and the longest pause between two looks when one does (it ends when a
/// present returns).
const IN_DRIVER: Duration = Duration::from_millis(1);
const PAUSE: Duration = Duration::from_micros(500);

/// Acquires for at most `limit`: `look(ns)` takes the lock, calls the driver
/// with that timeout and gives the lock up again. While `presents()` says one
/// is under way, `look` does not wait at all, and `pause` waits outside the
/// lock for it to return.
pub(crate) fn acquire_sliced(
    limit: Duration,
    mut look: impl FnMut(u64) -> Result<Acquired>,
    presents: impl Fn() -> bool,
    pause: impl Fn(Duration),
) -> Result<Acquired> {
    let t0 = Instant::now();
    loop {
        let wait = if presents() {
            Duration::ZERO
        } else {
            IN_DRIVER
        };
        match look(wait.as_nanos() as u64)? {
            Acquired::Timeout if t0.elapsed() < limit => {
                if presents() {
                    pause(PAUSE);
                } else if wait.is_zero() {
                    // It has just returned: look again at once.
                    std::thread::yield_now();
                }
            }
            got => return Ok(got),
        }
    }
}

impl Swapchain {
    /// Whether a flip finds its image already acquired.
    pub(crate) fn has_spare(&self) -> bool {
        self.spare.is_some()
    }

    /// The image [`Swapchain::fill_spare`] acquired, for this flip.
    pub(crate) fn take_spare(&mut self) -> Option<(u32, vk::Semaphore)> {
        self.spare.take()
    }

    /// Acquires the next flip's image too, if there is one now (never waits).
    /// The caller has just got this flip's, has no present on its way, and
    /// holds the swapchain's lock: the title then has at most three (one flip
    /// may be held behind its work), which [`Swapchain::present_ahead`] of 1
    /// says it may. Whether the swapchain is out of date.
    pub(crate) fn fill_spare(&mut self, dev: &Device) -> bool {
        if self.spare.is_some() || self.present_ahead() == 0 {
            return false;
        }
        match self.acquire_within(dev, 0) {
            Ok(Acquired::Image(i, s)) => {
                self.spare = Some((i, s));
                false
            }
            Ok(Acquired::OutOfDate) => true,
            // An error is the next flip's to meet, in its own acquire.
            Ok(Acquired::Timeout) | Err(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::submit_present::{PresentQueue, run};

    const MS: Duration = Duration::from_millis(1);

    /// The engine has no image to give until the present that waits for the
    /// lock is made. Held through the wait, the lock keeps both where they
    /// are; in slices the present goes and the acquire has its image.
    #[test]
    fn serial_acquire_lets_a_waiting_present_go() {
        for in_slices in [false, true] {
            let free = Arc::new(AtomicU32::new(0));
            let lock = Arc::new(Mutex::new(()));
            let q = Arc::new(PresentQueue::new());
            let worker = {
                let (free, lock, q) = (free.clone(), lock.clone(), q.clone());
                std::thread::spawn(move || {
                    run(&q, |()| {
                        // The flip's blit runs; then the present.
                        std::thread::sleep(5 * MS);
                        let _l = lock.lock().unwrap();
                        free.fetch_add(1, SeqCst);
                        Ok(())
                    });
                })
            };
            // `vkAcquireNextImageKHR` under the lock.
            let look = |ns: u64| {
                let _l = lock.lock().unwrap();
                let t0 = Instant::now();
                loop {
                    if free.load(SeqCst) > 0 {
                        return Ok(Acquired::Image(0, vk::Semaphore::null()));
                    }
                    if t0.elapsed() >= Duration::from_nanos(ns) {
                        return Ok(Acquired::Timeout);
                    }
                    std::thread::sleep(MS / 10);
                }
            };
            q.push(());
            let t0 = Instant::now();
            let got = if in_slices {
                acquire_sliced(2000 * MS, look, || q.unissued() > 0, |d| q.wait_returned(d))
            } else {
                look(300_000_000)
            };
            let image = matches!(got, Ok(Acquired::Image(..)));
            assert_eq!(image, in_slices, "after {:?}", t0.elapsed());
            q.stop();
            worker.join().unwrap();
        }
    }

    #[test]
    fn vk_cpu_acquire_waits_in_the_driver_only_when_no_present_does() {
        let waits = Mutex::new(Vec::new());
        let left = AtomicU32::new(3);
        let got = acquire_sliced(
            1000 * MS,
            |ns| {
                waits.lock().unwrap().push(ns);
                let n = waits.lock().unwrap().len();
                Ok(if n < 6 {
                    Acquired::Timeout
                } else {
                    Acquired::OutOfDate
                })
            },
            || left.load(SeqCst) > 0,
            |_| {
                left.fetch_sub(1, SeqCst);
            },
        );
        assert!(matches!(got, Ok(Acquired::OutOfDate)));
        let ms = 1_000_000;
        assert_eq!(*waits.lock().unwrap(), [0, 0, 0, ms, ms, ms]);
        // And it ends: the limit, or an error at once.
        let none = acquire_sliced(
            3 * MS,
            |_| Ok(Acquired::Timeout),
            || true,
            std::thread::sleep,
        );
        assert!(matches!(none, Ok(Acquired::Timeout)));
        let e = acquire_sliced(MS, |_| Err(Error::Unsupported("x")), || true, |_| ());
        assert!(e.is_err());
    }
}
