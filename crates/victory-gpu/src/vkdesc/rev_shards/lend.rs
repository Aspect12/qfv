//! The shards' lock: a reader-writer lock whose holder gets the priority of a
//! time-critical thread that waits for it (`VICTORY_VK_REV_SHARD_PI`, on; `=0`
//! off; flips in-run by A/B lap).
//!
//! **Why.** The descriptor sync runs at `THREAD_PRIORITY_TIME_CRITICAL`, and
//! the title's threads that take these locks at `HIGHEST`, where
//! `victory_mem::ceiling` leaves them. A computer has fewer processors than the
//! title has such threads, so one can lose its processor to another with a
//! shard held. In the worst syncs of a drive the submitting thread slept 11.91
//! of 11.93 ms and 10.26 of 10.28 ms behind one. Windows lends a waiter's
//! priority to the holder of neither a `Mutex` nor an `RwLock`.
//!
//! **What.** A holder says who it is in a [`Slot`] of the lock: one store and
//! one compare-exchange a hold, no system call. A time-critical thread that
//! still finds the lock taken after a short spin raises who holds it to its own
//! level, and then sleeps. The holder goes back to what it had once it has let
//! go of the lock, and of every other lock of this kind it has.
//!
//! **Only a time-critical waiter lends.** Nothing takes its processor halfway
//! through, and the holder has to wait for the end of a loan that has begun
//! ([`Slot::release`]). For the title's threads among themselves it would be
//! four system calls to be no better off than the threads around them.
//!
//! **Why no loan is lost or goes astray.**
//!
//! - *A thread that is gone, or another with its number:* a lender takes the
//!   slot from [`HELD`] to [`LENDING`] by an exchange of the one word that has
//!   the thread's number too, and the holder does not leave the slot (nor let
//!   go of the lock) while it says `LENDING`.
//! - *A thread left raised:* a slot ends as [`LENT`] only if its holder was
//!   raised, with the priority to go back to beside it. The holder reads both
//!   before it leaves the slot, and nobody can lend by a slot it has left. No
//!   loan is made to a thread that is at the top already, so what is noted is
//!   never the top.
//! - *Two lenders:* one wins the exchange. By the slots of two locks both may
//!   see, and note, the same priority; the second to come late sees the top and
//!   lends nothing. The thread goes back when its last lock is let go
//!   ([`Own::holds`]), so that lock is covered by the first one's loan.
//! - *Another holder than the one the waiter saw:* [`Lock::urgent`] says that a
//!   waiter sleeps, and whoever takes the lock past it raises itself. Not seen
//!   in time, a loan is not made: that costs what it did before, and no more.
//! - *The title sets the thread's priority meanwhile:* what it set stays, as
//!   with `ceiling`.

use std::cell::Cell;
use std::sync::atomic::{
    AtomicI32, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use std::sync::{LockResult, PoisonError, TryLockError, TryLockResult};

use victory_mem::ceiling::TOP;

use super::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Nobody has the slot.
const IDLE: u32 = 0;
/// The slot's thread holds the lock, at its own priority.
const HELD: u32 = 1;
/// A waiter is about to raise the thread, which must stay.
const LENDING: u32 = 2;
/// The thread was raised, from [`Slot::own`].
const LENT: u32 = 3;
/// It needed no raise (or could not be raised).
const KEPT: u32 = 4;

/// Readers of one lock at a time that can be raised; any more hold it as
/// they are.
const READERS: usize = 8;
/// Tries before a waiter asks the system for anything. (Some 1 us; most holds
/// are shorter.)
const SPINS: u32 = 64;

fn on() -> bool {
    #[cfg(test)]
    if tests::OFF.load(Relaxed) {
        return false;
    }
    crate::toggled!("VICTORY_VK_REV_SHARD_PI", on)
}

/// One holder of a lock.
#[derive(Default)]
struct Slot {
    /// The state ([`HELD`] and on), and the thread's number above it.
    word: AtomicU64,
    /// With [`LENT`]: the priority to go back to.
    own: AtomicI32,
}

impl Slot {
    /// Raises the slot's thread, if it holds the lock and was not looked at yet.
    /// Whether the slot has a thread.
    fn lend(&self) -> bool {
        let w = self.word.load(Relaxed);
        if w as u32 != HELD {
            return w as u32 != IDLE;
        }
        let as_state = |s: u32| w & !0xFFFF_FFFF | u64::from(s);
        if self
            .word
            .compare_exchange(w, as_state(LENDING), Acquire, Relaxed)
            .is_err()
        {
            return true;
        }
        // The thread stays in `release` until the store below.
        let end = match os::raise((w >> 32) as u32) {
            Some(own) => {
                self.own.store(own, Relaxed);
                LENT
            }
            None => KEPT,
        };
        self.word.store(as_state(end), Release);
        true
    }

    /// The holder leaves the slot, the lock still held.
    #[inline]
    fn release(&self) {
        let w = self.word.load(Relaxed);
        if w as u32 != HELD || self.word.compare_exchange(w, 0, Release, Relaxed).is_err() {
            self.release_slow();
        }
    }

    #[cold]
    fn release_slow(&self) {
        let mut n = 0u32;
        let state = loop {
            match self.word.load(Acquire) as u32 {
                // The lender is at the top, so a few system calls away.
                LENDING if n < 10_000 => std::hint::spin_loop(),
                LENDING => std::thread::yield_now(),
                s => break s,
            }
            n = n.saturating_add(1);
        };
        if state == LENT {
            let own = self.own.load(Relaxed);
            OWN.with(|o| {
                let mut v = o.get();
                v.back = v.back.min(own);
                o.set(v);
            });
        }
        self.word.store(0, Release);
    }
}

/// What a thread knows of itself.
#[derive(Clone, Copy)]
struct Own {
    /// Locks of this kind it holds.
    holds: u32,
    /// The priority to go back to when it holds none; [`NO_LOAN`]: it was not
    /// raised.
    back: i32,
}
const NO_LOAN: i32 = i32::MAX;

thread_local! {
    static OWN: Cell<Own> = const { Cell::new(Own { holds: 0, back: NO_LOAN }) };
}

/// A reader's slot, on a cache line of its own: readers beside each other share
/// the line of the lock's word and no other.
#[repr(align(64))]
#[derive(Default)]
struct Reader(Slot);

/// Leaves the slot when dropped.
struct Leaves<'a>(Option<&'a Slot>);

impl Drop for Leaves<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(s) = self.0 {
            s.release();
        }
    }
}

/// One lock fewer when dropped, and after the last the thread's own priority.
struct GoesBack;

impl Drop for GoesBack {
    #[inline]
    fn drop(&mut self) {
        let back = OWN.with(|o| {
            let mut v = o.get();
            v.holds -= 1;
            let back = v.back;
            if v.holds == 0 {
                v.back = NO_LOAN;
            }
            o.set(v);
            if v.holds == 0 { back } else { NO_LOAN }
        });
        if back != NO_LOAN {
            go_back(back);
        }
    }
}

#[cold]
fn go_back(own: i32) {
    os::go_back(own);
    /// Loans given back.
    static LOANS: AtomicU64 = AtomicU64::new(0);
    let loans = LOANS.fetch_add(1, Relaxed) + 1;
    if loans.is_power_of_two() {
        tracing::info!(loans, own, "vk rev shard: a holder was raised for the sync");
    }
}

/// A lock's guard. The fields go in this order: the slot while the lock is
/// held, the lock, and then the priority. (Lowered with the lock held, the
/// thread could lose its processor right there.)
pub(in crate::vkdesc) struct Guard<'a, G> {
    _slot: Leaves<'a>,
    guard: G,
    _back: GoesBack,
}

pub(in crate::vkdesc) type ReadGuard<'a, T> = Guard<'a, RwLockReadGuard<'a, T>>;
pub(in crate::vkdesc) type WriteGuard<'a, T> = Guard<'a, RwLockWriteGuard<'a, T>>;

impl<G: std::ops::Deref> std::ops::Deref for Guard<'_, G> {
    type Target = G::Target;
    #[inline]
    fn deref(&self) -> &G::Target {
        &self.guard
    }
}

impl<G: std::ops::DerefMut> std::ops::DerefMut for Guard<'_, G> {
    #[inline]
    fn deref_mut(&mut self) -> &mut G::Target {
        &mut self.guard
    }
}

/// An `RwLock` with the module's loans; it is used as one.
#[repr(align(64))]
pub(in crate::vkdesc) struct Lock<T> {
    writer: Slot,
    /// Time-critical threads that wait and may sleep.
    urgent: AtomicU32,
    lock: RwLock<T>,
    readers: [Reader; READERS],
}

impl<T> Lock<T> {
    pub(in crate::vkdesc) fn new(v: T) -> Self {
        Self {
            writer: Slot::default(),
            urgent: AtomicU32::new(0),
            lock: RwLock::new(v),
            readers: Default::default(),
        }
    }

    #[inline]
    pub(in crate::vkdesc) fn try_write(&self) -> TryLockResult<WriteGuard<'_, T>> {
        try_map(self.lock.try_write(), |g| self.held(g, Self::write_slot))
    }

    #[inline]
    pub(in crate::vkdesc) fn try_read(&self) -> TryLockResult<ReadGuard<'_, T>> {
        try_map(self.lock.try_read(), |g| self.held(g, Self::read_slot))
    }

    #[inline]
    pub(in crate::vkdesc) fn write(&self) -> LockResult<WriteGuard<'_, T>> {
        let got = match self.lock.try_write() {
            Ok(g) => Ok(g),
            Err(TryLockError::Poisoned(e)) => Err(e),
            Err(TryLockError::WouldBlock) => {
                self.wait(|| self.lock.try_write(), || self.lock.write())
            }
        };
        map(got, |g| self.held(g, Self::write_slot))
    }

    #[inline]
    pub(in crate::vkdesc) fn read(&self) -> LockResult<ReadGuard<'_, T>> {
        let got = match self.lock.try_read() {
            Ok(g) => Ok(g),
            Err(TryLockError::Poisoned(e)) => Err(e),
            Err(TryLockError::WouldBlock) => {
                self.wait(|| self.lock.try_read(), || self.lock.read())
            }
        };
        map(got, |g| self.held(g, Self::read_slot))
    }

    /// The lock, which was taken a moment ago.
    #[cold]
    fn wait<G>(
        &self,
        tried: impl Fn() -> TryLockResult<G>,
        sleep: impl FnOnce() -> LockResult<G>,
    ) -> LockResult<G> {
        if !on() {
            return sleep();
        }
        let tried = || match tried() {
            Ok(g) => Some(Ok(g)),
            Err(TryLockError::Poisoned(e)) => Some(Err(e)),
            Err(TryLockError::WouldBlock) => None,
        };
        for _ in 0..SPINS {
            if let Some(got) = tried() {
                return got;
            }
            std::hint::spin_loop();
        }
        if os::priority() < TOP {
            return sleep();
        }
        // First this, then the look at the slots: a holder that comes too late
        // for the look sees it (`held`).
        self.urgent.fetch_add(1, SeqCst);
        let mut got = None;
        for _ in 0..SPINS {
            got = tried();
            // No slot: its thread has the lock this moment and is about to
            // say so, or is about to let go.
            if got.is_some() || self.lend() {
                break;
            }
            std::hint::spin_loop();
        }
        let got = got.unwrap_or_else(sleep);
        self.urgent.fetch_sub(1, Relaxed);
        got
    }

    /// Raises all who hold the lock; whether anybody was found.
    fn lend(&self) -> bool {
        // (Not `any`, which stops at the first.)
        self.slots().fold(false, |any, s| s.lend() | any)
    }

    fn slots(&self) -> impl Iterator<Item = &Slot> {
        std::iter::once(&self.writer).chain(self.readers.iter().map(|r| &r.0))
    }

    /// `guard`, which the calling thread just got, with its slot by `slot`.
    #[inline]
    fn held<'a, G>(
        &'a self,
        guard: G,
        slot: impl FnOnce(&'a Self) -> Option<&'a Slot>,
    ) -> Guard<'a, G> {
        OWN.with(|o| {
            let mut v = o.get();
            v.holds += 1;
            o.set(v);
        });
        let slot = if on() { slot(self) } else { None };
        if self.urgent.load(Relaxed) != 0 {
            urgent(slot);
        }
        Guard {
            _slot: Leaves(slot),
            guard,
            _back: GoesBack,
        }
    }

    #[inline]
    fn write_slot(&self) -> Option<&Slot> {
        // Free: whoever held the lock before left it first.
        let s = &self.writer;
        debug_assert_eq!(s.word.load(Relaxed), 0);
        s.word.store(os::held_word(), Release);
        Some(s)
    }

    #[inline]
    fn read_slot(&self) -> Option<&Slot> {
        let w = os::held_word();
        // Windows counts threads in fours.
        let first = (w >> 34) as usize;
        (0..READERS)
            .map(|i| &self.readers[(first + i) % READERS].0)
            .find(|s| {
                s.word.load(Relaxed) == 0 && s.word.compare_exchange(0, w, Release, Relaxed).is_ok()
            })
    }
}

/// The calling thread took a lock that a time-critical one sleeps for.
#[cold]
fn urgent(slot: Option<&Slot>) {
    if let Some(s) = slot {
        s.lend();
    }
}

#[inline]
fn map<G, H>(r: LockResult<G>, f: impl FnOnce(G) -> H) -> LockResult<H> {
    match r {
        Ok(g) => Ok(f(g)),
        Err(e) => Err(PoisonError::new(f(e.into_inner()))),
    }
}

#[inline]
fn try_map<G, H>(r: TryLockResult<G>, f: impl FnOnce(G) -> H) -> TryLockResult<H> {
    match r {
        Ok(g) => Ok(f(g)),
        Err(TryLockError::Poisoned(e)) => {
            Err(TryLockError::Poisoned(PoisonError::new(f(e.into_inner()))))
        }
        Err(TryLockError::WouldBlock) => Err(TryLockError::WouldBlock),
    }
}

mod os {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, GetThreadPriority, OpenThread, SetThreadPriority,
        THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_INFORMATION,
    };

    use super::{HELD, TOP};

    /// The calling thread's word in a slot.
    #[inline]
    pub(super) fn held_word() -> u64 {
        // SAFETY: no arguments.
        u64::from(unsafe { GetCurrentThreadId() }) << 32 | u64::from(HELD)
    }

    /// The calling thread's priority. (An error reads as `i32::MAX`.)
    pub(super) fn priority() -> i32 {
        // SAFETY: the pseudo handle of the calling thread.
        unsafe { GetThreadPriority(GetCurrentThread()) }
    }

    /// Puts the thread numbered `tid`, which is alive, at the top. What it had;
    /// `None`: it is as it was.
    pub(super) fn raise(tid: u32) -> Option<i32> {
        // SAFETY: no arguments; a pseudo handle.
        if tid == unsafe { GetCurrentThreadId() } {
            // SAFETY: as above.
            return raise_by(unsafe { GetCurrentThread() });
        }
        // (`THREAD_SET_LIMITED_INFORMATION` would do on Windows, not on wine.)
        let access = THREAD_SET_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION;
        // SAFETY: takes no pointers.
        let h = unsafe { OpenThread(access, 0, tid) };
        if h.is_null() {
            return None;
        }
        let had = raise_by(h);
        // SAFETY: opened above.
        unsafe { CloseHandle(h) };
        had
    }

    fn raise_by(h: HANDLE) -> Option<i32> {
        // SAFETY: a thread's handle with the right to ask.
        let own = unsafe { GetThreadPriority(h) };
        // (An error reads as `i32::MAX`.)
        // SAFETY: with the right to set, too.
        (own < TOP && unsafe { SetThreadPriority(h, TOP) } != 0).then_some(own)
    }

    /// The calling thread at `own` again, unless somebody else set another.
    pub(super) fn go_back(own: i32) {
        if priority() == TOP {
            // SAFETY: the pseudo handle of the calling thread.
            unsafe { SetThreadPriority(GetCurrentThread(), own) };
        }
    }
}

#[cfg(test)]
mod tests;
