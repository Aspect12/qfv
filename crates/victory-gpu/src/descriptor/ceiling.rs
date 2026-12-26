//! No thread below the title's job threads holds a lock that the descriptor
//! sync takes (`VICTORY_VK_DESC_CEILING`, on; `=0` off).
//!
//! The sync before a flush ([`super::sync_heaps`]) writes slots under the
//! reverse map's shards, reads the views' table, and tells `vk_tex` which
//! textures got their first name. Its helpers run above the job threads
//! (`victory_vk::feed_prio::share_sync`), which does nothing for a thread that
//! *holds* what they wait for. These held such locks at the priority they
//! happened to have:
//!
//! - the title's streaming thread, which it runs below its job threads, in
//!   `Create*View`, `CopyDescriptors*` and the release of a resource;
//! - `vk-eager-stale` (normal), with the stale lock of up to a batch of
//!   textures while it asked every shard who names them;
//! - `vk-create-pin` (normal), with the memory engine's unpin log, which the
//!   sync takes on the submitting thread itself.
//!
//! Such a holder can lose its processor to a job thread in the middle, and the
//! sync then sleeps until it gets one again. That fits a drive's timeline (run
//! 2896), which did not name the holder: two of the twelve longest gaps had a
//! sync of 6 and 7.9 ms (0.2 ms as a rule), and in one of them the thread had a
//! processor for 1 % of the time. [`super::sync_slow`] says which part it was.
//! Each of them now holds the locks at the ceiling (`victory_mem::ceiling`); a
//! thread at the job threads' priority pays one thread-local read.
//!
//! The submitting thread is on the way of everything behind it, but level with
//! the job threads. So it runs the sync at the ceiling too
//! ([`Caller`], `VICTORY_VK_SYNC_CALLER_CEILING`, on; `=0` off).

use victory_mem::ceiling::{self, Ceiling};

/// The calling thread at the locks' ceiling until dropped, if it is below the
/// title's job threads. Bind it before the lock it is for.
#[inline]
pub(crate) fn lock_ceiling() -> Option<Ceiling> {
    on().then(ceiling::raise)
}

#[inline]
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if tests::OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    crate::toggled!("VICTORY_VK_DESC_CEILING", on)
}

/// The submitting thread's priority while it syncs (module notes): the
/// ceiling, and then what it had. One that the title sets meanwhile stays.
#[must_use = "the priority goes back when this is dropped"]
pub(super) struct Caller(Option<i32>);

#[cfg(windows)]
impl Caller {
    pub(super) fn raise() -> Caller {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority,
        };
        if !crate::toggled!("VICTORY_VK_SYNC_CALLER_CEILING", on) || !ceiling::on() {
            return Caller(None);
        }
        // SAFETY: the pseudo handle of the calling thread.
        let own = unsafe { GetThreadPriority(GetCurrentThread()) };
        // (An error reads as `i32::MAX`.)
        let up = own < ceiling::TOP
            // SAFETY: as above.
            && unsafe { SetThreadPriority(GetCurrentThread(), ceiling::TOP) } != 0;
        Caller(up.then_some(own))
    }
}

#[cfg(windows)]
impl Drop for Caller {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority,
        };
        if let Some(own) = self.0 {
            // SAFETY: the pseudo handle of the calling thread.
            unsafe {
                if GetThreadPriority(GetCurrentThread()) == ceiling::TOP {
                    SetThreadPriority(GetCurrentThread(), own);
                }
            }
        }
    }
}

/// Called with one of the module's locks held: a test's thread that is below
/// the job threads loses its processor here ([`tests::starve`]).
#[inline(always)]
pub(crate) fn holding() {
    #[cfg(all(test, windows))]
    tests::holding();
}

#[cfg(all(test, windows))]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
    use std::time::Duration;

    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority,
    };

    use super::*;

    /// The switch off (a test's A/B).
    pub(crate) static OFF: AtomicBool = AtomicBool::new(false);
    /// How often a holder was starved.
    pub(crate) static STARVED: AtomicU32 = AtomicU32::new(0);

    thread_local! {
        static STARVES: Cell<Option<Duration>> = const { Cell::new(None) };
    }

    fn priority() -> i32 {
        // SAFETY: the pseudo handle of the calling thread.
        unsafe { GetThreadPriority(GetCurrentThread()) }
    }

    /// The calling thread runs below the job threads from now, on a computer
    /// where they are always ready: with a lock held it is off its processor
    /// for `by`, unless it was raised.
    pub(crate) fn starve(by: Duration) {
        // SAFETY: the pseudo handle of the calling thread.
        assert_ne!(unsafe { SetThreadPriority(GetCurrentThread(), -1) }, 0);
        STARVES.with(|s| s.set(Some(by)));
    }

    pub(super) fn holding() {
        if let Some(by) = STARVES.with(Cell::get)
            && priority() < ceiling::FLOOR
        {
            STARVED.fetch_add(1, Relaxed);
            std::thread::sleep(by);
        }
    }

    #[test]
    fn serial_the_syncing_thread_gets_its_own_priority_back() {
        std::thread::spawn(|| {
            for own in [2, 1, -1] {
                // SAFETY: the pseudo handle of the calling thread.
                assert_ne!(unsafe { SetThreadPriority(GetCurrentThread(), own) }, 0);
                let up = Caller::raise();
                assert_eq!(priority(), ceiling::TOP);
                drop(up);
                assert_eq!(priority(), own);
            }
            let up = Caller::raise();
            // The title sets one of its own meanwhile.
            // SAFETY: as above.
            assert_ne!(unsafe { SetThreadPriority(GetCurrentThread(), 1) }, 0);
            drop(up);
            assert_eq!(priority(), 1);
        })
        .join()
        .unwrap();
    }
}
