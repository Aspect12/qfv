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
//! (`VICTORY_VK_ARM_FRESH_ASYNC`, [`Engine::arm_split_fresh`]), and waits for
//! what it reads next only: the re-arms before it hashes the pushes
//! ([`ArmTicket::wait_pushes`]), each new page before it copies that page
//! ([`ArmTicket::wait_fresh`]).
//!
//! **A wait does the work** (`VICTORY_VK_ARM_HELP`, [`super::arm_work`]). The
//! helper is one thread, at the title's own priority until it runs. On a busy
//! PC the release slept until the helper got a processor, for a protect of a
//! few microseconds, and the pool's threads copied the new pages at the pace
//! of the helper's guards (~8 us a page). Now whoever needs a protect that
//! nobody has begun does it, and an arm of [`INLINE_OPS`] or fewer never goes
//! to the helper.
//!
//! One helper, FIFO: a second release (another queue's) queues behind the
//! first. If the helper can't be started, the protect runs inline.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

use super::arm_work::ArmWork;
use victory_mem::engine::p99;
use victory_mem::{Engine, PhysPage};

/// An arm of so few re-arms is done at once: waking the helper costs as much.
const INLINE_OPS: usize = 2;

enum Job {
    Arm(Arc<ArmWork>),
    /// Other work of the release's (`release::hot_early`).
    Run(Box<dyn FnOnce() + Send>),
}

/// The jobs to do, and where the helper waits for one.
struct Helper {
    jobs: Mutex<VecDeque<Job>>,
    work: Condvar,
}

/// The helper, started on first use; `None` if its thread could not start.
fn helper() -> Option<&'static Helper> {
    static H: OnceLock<Option<&'static Helper>> = OnceLock::new();
    *H.get_or_init(|| {
        let h: &'static Helper = Box::leak(Box::new(Helper {
            jobs: Mutex::default(),
            work: Condvar::new(),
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
            let mut jobs = h.jobs.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if let Some(j) = jobs.pop_front() {
                    break j;
                }
                jobs = h.work.wait(jobs).unwrap_or_else(PoisonError::into_inner);
            }
        };
        match job {
            // (A protect that panics is the waiter's panic: `ArmWork::need`.)
            Job::Arm(w) => {
                let run = || std::panic::AssertUnwindSafe(|| w.run_all());
                while std::panic::catch_unwind(run()).is_err() {}
            }
            Job::Run(f) => {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            }
        }
    }
}

fn push(h: &Helper, job: Job) {
    h.jobs
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push_back(job);
    h.work.notify_one();
}

fn post(h: &Helper, work: &Arc<ArmWork>) {
    push(h, Job::Arm(work.clone()));
}

/// `f` on the helper, behind what it has to do. `false` (not run) without one.
pub(super) fn post_run(f: Box<dyn FnOnce() + Send>) -> bool {
    helper().map(|h| push(h, Job::Run(f))).is_some()
}

/// A protect under way (or done inline). Wait before reading any byte of the
/// submission.
pub(crate) struct ArmTicket {
    /// `None`: nothing to wait for.
    work: Option<Arc<ArmWork>>,
    /// Its counters' side.
    on: bool,
    /// The new pages, each with its place in [`ArmWork::fresh`].
    fresh: victory_mem::fxhash::FxHashMap<PhysPage, usize>,
}

impl ArmTicket {
    /// Nothing under way.
    fn done(on: bool) -> ArmTicket {
        ArmTicket {
            work: None,
            on,
            fresh: Default::default(),
        }
    }

    fn of(work: Arc<ArmWork>, on: bool) -> ArmTicket {
        let fresh = work.fresh().iter().copied().zip(0..).collect();
        ArmTicket {
            work: Some(work),
            on,
            fresh,
        }
    }

    /// Waits until the bytes of the pushed `pages` may be read: for the
    /// re-arms, and for any of them that is newly backed.
    pub(crate) fn wait_pushes(&self, pages: impl Iterator<Item = PhysPage>) {
        let Some(work) = &self.work else {
            return;
        };
        let t = std::time::Instant::now();
        work.need_all(work.rearm_parts());
        if !self.fresh.is_empty() {
            for p in pages {
                if let Some(&k) = self.fresh.get(&p) {
                    work.need(work.part_of(k));
                }
            }
        }
        victory_mem::w28b::add_since(self.on, victory_mem::w28b::C_ARM_WAIT_NS, t);
    }

    /// Waits until the bytes of the newly backed `page` may be read (any
    /// thread; a page that is not this arm's: for all of it).
    pub(crate) fn wait_fresh(&self, page: PhysPage) {
        let Some(work) = &self.work else {
            return;
        };
        match self.fresh.get(&page) {
            Some(&k) => work.need(work.part_of(k)),
            None => work.need_all(work.all_parts()),
        }
    }

    /// Waits for the whole arm (once; later calls return at once).
    pub(crate) fn wait(&mut self) {
        let Some(work) = self.work.take() else {
            return;
        };
        let t = std::time::Instant::now();
        work.need_all(work.all_parts());
        victory_mem::w28b::add_since(self.on, victory_mem::w28b::C_ARM_WAIT_NS, t);
    }
}

impl Drop for ArmTicket {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            self.wait();
        } else if let Some(work) = self.work.take() {
            work.abandon();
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
        let help = p99::arm_help_on();
        if ops.is_empty() {
            // Nothing to wait for: the protector's (empty) call inline, as
            // `arm` makes it.
            engine.arm_protect(&ops);
            return ArmTicket::done(on);
        }
        let few = help && ops.fresh().is_empty() && ops.ops().len() <= INLINE_OPS;
        let Some(h) = (if few { None } else { helper() }) else {
            victory_mem::w28b::add(on, victory_mem::w28b::C_ARM_INLINE, 1);
            engine.arm_protect(&ops);
            return ArmTicket::done(on);
        };
        victory_mem::w28b::add(on, victory_mem::w28b::C_ARM_ASYNC, 1);
        let work = Arc::new(ArmWork::new(engine.clone(), ops, help));
        post(h, &work);
        return ArmTicket::of(work, on);
    }
    engine.arm(plan);
    ArmTicket::done(on)
}

/// `work` on the helper, for [`super::arm_work`]'s benchmark.
#[cfg(test)]
pub(super) fn post_for_bench(work: &Arc<ArmWork>) -> ArmTicket {
    post(helper().expect("helper"), work);
    ArmTicket::of(work.clone(), true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_mem::engine::ArmOps;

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
            let work = Arc::new(ArmWork::new(e.clone(), ops, round == 2));
            post(h, &work);
            let mut t = ArmTicket::of(work, true);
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
        const N: u32 = 200;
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
        // The helper alone does the parts.
        let ops = e.arm_split_fresh(&plan, true).expect("newly backed");
        let work = Arc::new(ArmWork::new(e.clone(), ops, false));
        post(helper().expect("helper"), &work);
        let mut t = ArmTicket::of(work, true);
        // Dropped before the ticket, so a failed check cannot leave it waiting.
        let go = go;
        // Nothing pushed: nothing to wait for but the job's start.
        t.wait_pushes(std::iter::empty());
        assert!(seen.lock().unwrap().is_empty());
        let chunk = if p99::arm_coalesce_on() {
            p99::ARM_RUN_MAX as u32
        } else {
            p99::ARM_CHUNK as u32
        };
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
