//! The protects of one release's arm in parts that any thread may take: the
//! `vk-arm` helper ([`super::arm_async`]), the submitting thread when it waits
//! for one, and the pool's threads that copy the newly backed pages.
//!
//! A part is taken once (`FREE` to `TAKEN`) and is `DONE` when its protects
//! are. [`ArmWork::need`] returns once a part is done: it takes the part if
//! nobody has (`VICTORY_VK_ARM_HELP`), and waits only for one under way.
//! Without that switch only the helper takes parts, in order.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use victory_mem::engine::ArmOps;
use victory_mem::{Engine, PhysPage};

const FREE: u8 = 0;
const TAKEN: u8 = 1;
const DONE: u8 = 2;

pub(super) struct ArmWork {
    engine: Arc<Engine>,
    ops: ArmOps,
    /// Who needs a part may take it.
    help: bool,
    /// The ends of the parts of re-arms, the first ones, and of those of the new
    /// pages ([`Engine::arm_parts`]).
    ends: [Vec<usize>; 2],
    parts: Box<[AtomicU8]>,
    /// No part before this one is free.
    next: AtomicUsize,
    panicked: AtomicBool,
    waiters: AtomicU32,
    park: Mutex<()>,
    done: Condvar,
}

impl ArmWork {
    pub(super) fn new(engine: Arc<Engine>, ops: ArmOps, help: bool) -> ArmWork {
        let ends = engine.arm_parts(&ops, help);
        let n = ends[0].len() + ends[1].len();
        ArmWork {
            engine,
            ops,
            help,
            ends,
            parts: (0..n).map(|_| AtomicU8::new(FREE)).collect(),
            next: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            waiters: AtomicU32::new(0),
            park: Mutex::new(()),
            done: Condvar::new(),
        }
    }

    pub(super) fn fresh(&self) -> &[PhysPage] {
        self.ops.fresh()
    }

    /// The parts of the re-arms.
    pub(super) fn rearm_parts(&self) -> std::ops::Range<usize> {
        0..self.ends[0].len()
    }

    pub(super) fn all_parts(&self) -> std::ops::Range<usize> {
        0..self.parts.len()
    }

    /// The part of the new page at place `k` of [`fresh`](Self::fresh).
    pub(super) fn part_of(&self, k: usize) -> usize {
        self.ends[0].len() + self.ends[1].partition_point(|&end| end <= k)
    }

    /// Takes the free parts in turn until none is left.
    pub(super) fn run_all(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.parts.len() {
                return;
            }
            self.take(i);
        }
    }

    /// Does part `i` if it is free.
    fn take(&self, i: usize) -> bool {
        if self.parts[i]
            .compare_exchange(FREE, TAKEN, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        // Also when a protect panics: nobody waits for good, and every waiter
        // panics too ([`need`](Self::need)).
        struct Finish<'a>(&'a ArmWork, usize);
        impl Drop for Finish<'_> {
            fn drop(&mut self) {
                let w = self.0;
                if std::thread::panicking() {
                    w.panicked.store(true, Ordering::Relaxed);
                }
                w.parts[self.1].store(DONE, Ordering::SeqCst);
                if w.waiters.load(Ordering::SeqCst) != 0 {
                    drop(w.park.lock().unwrap_or_else(PoisonError::into_inner));
                    w.done.notify_all();
                }
            }
        }
        let _finish = Finish(self, i);
        let part = |ends: &[usize], i: usize| i.checked_sub(1).map_or(0, |b| ends[b])..ends[i];
        let [rearms, new] = &self.ends;
        let (rearm, fresh) = match i.checked_sub(rearms.len()) {
            None => (part(rearms, i), 0..0),
            Some(k) => (0..0, part(new, k)),
        };
        self.engine.arm_protect_part(&self.ops, rearm, fresh);
        true
    }

    /// Returns once part `i` is done. Panics if a protect of the arm did.
    pub(super) fn need(&self, i: usize) {
        if self.parts[i].load(Ordering::Acquire) != DONE && !(self.help && self.take(i)) {
            self.wait_done(i);
        }
        assert!(
            !self.panicked.load(Ordering::Relaxed),
            "vk-arm: a release's protect panicked"
        );
    }

    /// Returns once `parts` are done. Of the free ones it takes the last
    /// first: the helper goes from the front, and one that came the same way
    /// met it at each part and waited there, with the rest still free.
    pub(super) fn need_all(&self, parts: std::ops::Range<usize>) {
        if self.help {
            for i in parts.clone().rev() {
                if self.parts[i].load(Ordering::Relaxed) == FREE {
                    self.take(i);
                }
            }
        }
        parts.for_each(|i| self.need(i));
    }

    /// Waits for part `i`, whoever does it.
    fn wait_done(&self, i: usize) {
        // A short spin: a protect is often a few microseconds from done.
        for _ in 0..2000 {
            if self.parts[i].load(Ordering::Acquire) == DONE {
                return;
            }
            std::hint::spin_loop();
        }
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let mut g = self.park.lock().unwrap_or_else(PoisonError::into_inner);
        while self.parts[i].load(Ordering::SeqCst) != DONE {
            g = self.done.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        drop(g);
        self.waiters.fetch_sub(1, Ordering::SeqCst);
    }

    /// The release unwinds: every part is still done (the guard table has
    /// them armed already), and none runs past this. Never panics.
    pub(super) fn abandon(&self) {
        for i in 0..self.parts.len() {
            let run = std::panic::AssertUnwindSafe(|| self.take(i));
            if !std::panic::catch_unwind(run).unwrap_or(true) {
                self.wait_done(i);
            }
        }
    }
}

#[cfg(test)]
#[path = "arm_work_tests.rs"]
mod tests;
