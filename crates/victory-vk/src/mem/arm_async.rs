//! Wave 28B (`victory_mem::w28b`): the release's re-arm protect on a helper
//! thread (`vk-arm`), while the submitting thread takes the binds and builds
//! the copy plan, which read no title byte.
//!
//! Order kept: the guard table's step runs on the submitting thread first
//! ([`Engine::arm_split`]); the protect ([`Engine::arm_protect`]) runs here;
//! the release waits for it ([`ArmTicket::wait`]) before it reads any byte of
//! the submission (the hash, the copy, the final check, the claim audit), so
//! a store after the protect faults and is logged for the next release, as
//! with the inline arm. A ticket that is dropped waits too.
//!
//! A release that newly backs pages leaves those to the helper too
//! (`VICTORY_VK_ARM_FRESH_ASYNC`, [`Engine::arm_split_fresh`]). The helper does
//! the re-arms first, then the new pages in order, and the release waits for
//! what it reads next only: the re-arms before it hashes the pushes
//! ([`ArmTicket::wait_pushes`]), each new page before it copies that page
//! ([`ArmTicket::wait_fresh`]).
//!
//! One helper, FIFO: a second release (another queue's) queues behind the
//! first. If the helper can't be started, the protect runs inline.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use victory_mem::engine::ArmOps;
use victory_mem::{Engine, PhysPage};

struct Job {
    engine: Arc<Engine>,
    ops: ArmOps,
    steps: Arc<Steps>,
}

/// How far a job is: 0 not begun, `1 + k` once the re-arms and the first `k`
/// new pages are done, `usize::MAX` once it is over.
#[derive(Default)]
struct Steps(AtomicUsize);

#[derive(Default)]
struct State {
    jobs: VecDeque<Job>,
    /// Jobs queued so far (a job's number is this after its push).
    queued: u64,
    /// A job panicked on the helper (its waiter panics too).
    panicked: bool,
}

struct Helper {
    state: Mutex<State>,
    /// The helper waits here for a job.
    work: Condvar,
    /// Waiters wait here for `done`.
    finished: Condvar,
    /// Jobs finished so far (in order).
    done: AtomicU64,
}

fn lock(h: &Helper) -> MutexGuard<'_, State> {
    h.state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The helper, started on first use; `None` if its thread could not start.
fn helper() -> Option<&'static Helper> {
    static H: OnceLock<Option<&'static Helper>> = OnceLock::new();
    *H.get_or_init(|| {
        let h: &'static Helper = Box::leak(Box::new(Helper {
            state: Mutex::new(State::default()),
            work: Condvar::new(),
            finished: Condvar::new(),
            done: AtomicU64::new(0),
        }));
        std::thread::Builder::new()
            .name("vk-arm".into())
            .spawn(move || run(h))
            .ok()
            .map(|_| h)
    })
}

fn run(h: &'static Helper) {
    // As the vk-par workers: the title's own priority, so a title thread
    // does not hold the release's protect up.
    crate::set_current_thread_priority(2);
    loop {
        // The release waits for the protect, which holds the views' stripes.
        crate::feed_prio::apply_shared(2);
        let job = {
            let mut s = lock(h);
            loop {
                if let Some(j) = s.jobs.pop_front() {
                    break j;
                }
                s = h.work.wait(s).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            job.engine.arm_protect_steps(&job.ops, &mut |k| {
                job.steps.0.store(1 + k, Ordering::Release);
                // The lock: a waiter that saw the old step is asleep by then.
                drop(lock(h));
                h.finished.notify_all();
            });
        }))
        .is_ok();
        let steps = job.steps.clone();
        drop(job);
        let mut s = lock(h);
        if !ok {
            s.panicked = true;
        }
        steps.0.store(usize::MAX, Ordering::Release);
        h.done.fetch_add(1, Ordering::Release);
        drop(s);
        h.finished.notify_all();
    }
}

/// A protect under way on the helper (or done inline). Wait before reading
/// any byte of the submission.
pub(crate) struct ArmTicket {
    /// The job's number on the helper (0: nothing to wait for).
    n: u64,
    /// Its counters' side.
    on: bool,
    steps: Arc<Steps>,
    /// The new pages, each with its place in the helper's order.
    fresh: victory_mem::fxhash::FxHashMap<PhysPage, usize>,
}

impl ArmTicket {
    /// Nothing under way.
    fn done(on: bool) -> ArmTicket {
        ArmTicket {
            n: 0,
            on,
            steps: Arc::default(),
            fresh: Default::default(),
        }
    }

    /// Waits until the job's step is `at` or later.
    fn wait_step(&self, at: usize) {
        if self.n == 0 || self.steps.0.load(Ordering::Acquire) >= at {
            return;
        }
        let Some(h) = helper() else {
            return;
        };
        let mut spins = 0u32;
        while spins < 2000 {
            if self.steps.0.load(Ordering::Acquire) >= at {
                return;
            }
            std::hint::spin_loop();
            spins += 1;
        }
        let mut s = lock(h);
        while self.steps.0.load(Ordering::Acquire) < at {
            s = h.finished.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Waits until the bytes of the pushed `pages` may be read: for the
    /// re-arms, and for any of them that is newly backed.
    pub(crate) fn wait_pushes(&self, pages: impl Iterator<Item = PhysPage>) {
        if self.n == 0 {
            return;
        }
        let t = std::time::Instant::now();
        let at = if self.fresh.is_empty() {
            1
        } else {
            1 + pages
                .filter_map(|p| self.fresh.get(&p))
                .map(|&k| k + 1)
                .max()
                .unwrap_or(0)
        };
        self.wait_step(at);
        victory_mem::w28b::add_since(self.on, victory_mem::w28b::C_ARM_WAIT_NS, t);
    }

    /// Waits until the bytes of the newly backed `page` may be read (any
    /// thread; a page that is not this job's: for the whole job).
    pub(crate) fn wait_fresh(&self, page: PhysPage) {
        if self.n != 0 {
            self.wait_step(self.fresh.get(&page).map_or(usize::MAX, |&k| k + 2));
        }
    }

    /// Waits for the protect (once; later calls return at once).
    pub(crate) fn wait(&mut self) {
        let n = std::mem::take(&mut self.n);
        if n == 0 {
            return;
        }
        let Some(h) = helper() else {
            return;
        };
        if h.done.load(Ordering::Acquire) >= n {
            return;
        }
        let t = std::time::Instant::now();
        // A short spin: the protect is often a few microseconds from done.
        let mut spins = 0u32;
        while h.done.load(Ordering::Acquire) < n && spins < 2000 {
            std::hint::spin_loop();
            spins += 1;
        }
        if h.done.load(Ordering::Acquire) < n {
            let mut s = lock(h);
            while h.done.load(Ordering::Acquire) < n {
                s = h.finished.wait(s).unwrap_or_else(PoisonError::into_inner);
            }
            let panicked = s.panicked;
            drop(s);
            assert!(!panicked, "vk-arm: a release's protect panicked");
        }
        victory_mem::w28b::add_since(self.on, victory_mem::w28b::C_ARM_WAIT_NS, t);
    }
}

impl Drop for ArmTicket {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            self.wait();
        } else if self.n != 0 {
            // Unwinding already: still never leave a protect running past
            // the release, but don't panic again.
            if let Some(h) = helper() {
                let mut s = lock(h);
                while h.done.load(Ordering::Acquire) < self.n {
                    s = h.finished.wait(s).unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
    }
}

/// The release's arm: with Wave 28B on, the table step here and the protect
/// (of the pages not newly backed) on the helper (the returned ticket waits
/// for it); otherwise `arm` inline, as before (the ticket has nothing to wait
/// for).
///
/// `on`: the release's read of `victory_mem::w28b::on`.
pub(crate) fn arm(engine: &Arc<Engine>, plan: &victory_mem::SubmissionPlan, on: bool) -> ArmTicket {
    // A release that newly backed pages protects those itself and leaves the
    // rest to the helper (`VICTORY_VK_ARM_SPLIT_BACKED`).
    if on
        && let Some(ops) = engine
            .arm_split(plan, on)
            .or_else(|| engine.arm_split_fresh(plan, on))
            .or_else(|| engine.arm_split_backed(plan, on))
    {
        if ops.is_empty() {
            // Nothing to wait for: the protector's (empty) call inline, as
            // `arm` makes it.
            engine.arm_protect(&ops);
            return ArmTicket::done(on);
        }
        let Some(h) = helper() else {
            victory_mem::w28b::add(on, victory_mem::w28b::C_ARM_INLINE, 1);
            engine.arm_protect(&ops);
            return ArmTicket::done(on);
        };
        victory_mem::w28b::add(on, victory_mem::w28b::C_ARM_ASYNC, 1);
        let steps = Arc::<Steps>::default();
        let fresh = ops.fresh().iter().copied().zip(0..).collect();
        let n = {
            let mut s = lock(h);
            s.jobs.push_back(Job {
                engine: engine.clone(),
                ops,
                steps: steps.clone(),
            });
            s.queued += 1;
            s.queued
        };
        h.work.notify_one();
        return ArmTicket {
            n,
            on,
            steps,
            fresh,
        };
    }
    engine.arm(plan);
    ArmTicket::done(on)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A protector that records each call's ops after a delay, so a ticket
    /// that did not wait would see nothing recorded.
    struct Slow(Arc<Mutex<Vec<victory_mem::guard::GuardOp>>>);

    impl victory_mem::engine::Protector for Slow {
        fn protect(&self, ops: &[victory_mem::guard::GuardOp]) {
            std::thread::sleep(std::time::Duration::from_millis(20));
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend_from_slice(ops);
        }
    }

    #[test]
    fn vk_cpu_w28b_an_empty_plan_needs_no_wait_and_a_ticket_with_nothing_returns() {
        let e = Arc::new(Engine::new(victory_mem::Range::new(
            0x8_0000_0000,
            0x100_0000,
        )));
        let seen = Arc::new(Mutex::new(Vec::new()));
        e.set_protector(Box::new(Slow(seen.clone())));
        let plan = e.begin_submission(1, &[]);
        let mut t = arm(&e, &plan, true);
        t.wait();
        t.wait();
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn vk_cpu_w28b_the_ticket_waits_for_the_helpers_protect() {
        // Queue jobs straight onto the helper and wait: each wait returns
        // only after its protect ran (the protector sleeps first).
        let e = Arc::new(Engine::new(victory_mem::Range::new(
            0x8_0000_0000,
            0x100_0000,
        )));
        let seen = Arc::new(Mutex::new(Vec::new()));
        e.set_protector(Box::new(Slow(seen.clone())));
        let h = helper().expect("helper");
        for round in 1..=3usize {
            let ops = ArmOps::for_tests(vec![victory_mem::guard::GuardOp {
                page: victory_mem::PhysPage {
                    section: victory_mem::SectionId(1),
                    page: round as u32,
                },
                units: 0xffff,
                to: victory_mem::guard::Protect::WriteGuard,
            }]);
            let n = {
                let mut s = lock(h);
                s.jobs.push_back(Job {
                    engine: e.clone(),
                    ops,
                    steps: Arc::default(),
                });
                s.queued += 1;
                s.queued
            };
            h.work.notify_one();
            let mut t = ArmTicket::done(true);
            t.n = n;
            t.wait();
            assert_eq!(
                seen.lock().unwrap().len(),
                round,
                "the protect ran before the wait returned"
            );
        }
    }

    /// Newly backed pages on the helper: a page's wait returns once that
    /// page's own protect ran, with the rest still to come; the re-arms are
    /// first; the ticket's wait covers them all.
    #[test]
    fn vk_cpu_p99_a_new_page_is_waited_for_alone() {
        use victory_mem::guard::GuardOp;
        use victory_mem::{Backing, PAGE, Range, SectionId};
        /// Records the ops; past the first call, waits to be let go.
        struct Gated(
            Arc<Mutex<Vec<GuardOp>>>,
            Mutex<std::sync::mpsc::Receiver<()>>,
        );
        impl victory_mem::engine::Protector for Gated {
            fn protect(&self, ops: &[GuardOp]) {
                if ops.is_empty() {
                    return;
                }
                let _ = self.1.lock().unwrap().recv();
                self.0.lock().unwrap().extend_from_slice(ops);
            }
        }
        const N: u32 = 100;
        let base = 0x8_0000_0000;
        let all = Range::new(base, u64::from(N) * PAGE);
        let e = Arc::new(Engine::new(all));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let (go, gate) = std::sync::mpsc::channel();
        e.set_protector(Box::new(Gated(seen.clone(), Mutex::new(gate))));
        let page = |n: u32| PhysPage {
            section: SectionId(1),
            page: n,
        };
        for n in 0..N {
            e.map(base + u64::from(n) * PAGE, page(n));
        }
        let plan = e.begin_submission(1, &[all]);
        let backed: Vec<_> = plan
            .back
            .iter()
            .map(|&p| {
                let page = p.page;
                (p, Backing { block: 1, page })
            })
            .collect();
        assert_eq!(backed.len() as u32, N);
        e.backed_many(&backed);
        let mut t = arm(&e, &plan, true);
        // Dropped before the ticket, so a failed check cannot leave it waiting.
        let go = go;
        // Nothing pushed: nothing to wait for but the job's start.
        t.wait_pushes(std::iter::empty());
        assert!(seen.lock().unwrap().is_empty());
        let chunk = victory_mem::engine::p99::ARM_CHUNK as u32;
        for k in 0..N.div_ceil(chunk) {
            go.send(()).unwrap();
            let last = ((k + 1) * chunk).min(N) - 1;
            t.wait_fresh(page(last));
            let n = seen.lock().unwrap().len() as u32;
            assert_eq!(n, last + 1, "its own chunk, and no later one");
            // The last pages are not in the guard table before their turn.
            assert!(k != 0 || e.guards.tracked(page(N - 1)).is_none());
        }
        t.wait();
        assert_eq!(seen.lock().unwrap().len() as u32, N);
    }
}
