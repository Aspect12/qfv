//! The hot runs' hash on the `vk-arm` helper while the release sends the
//! ring's DMA (`victory_mem`'s `engine/hot_early.rs` says why it may). The helper has
//! nothing else to do then: the arm comes after `begin_submission`.

use std::sync::{Arc, Condvar, Mutex, PoisonError};

use victory_mem::Engine;
use victory_mem::engine::HotHashes;

enum State {
    Queued,
    Running,
    /// `None`: the hash panicked (the release hashes the runs itself).
    Done(Option<HotHashes>),
    Dropped,
}

struct Job {
    state: Mutex<State>,
    done: Condvar,
}

/// A hash asked for ahead of the memory half ([`start`]).
pub(crate) struct HotTicket(Arc<Job>);

/// Starts the hash of the hot runs the next `begin_submission` will judge.
/// The release's lists are recorded and their waits met. `None`: too few.
pub(crate) fn start(engine: &Arc<Engine>) -> Option<HotTicket> {
    let runs = engine.hot_early_runs()?;
    let job = Arc::new(Job {
        state: Mutex::new(State::Queued),
        done: Condvar::new(),
    });
    let (e, j) = (engine.clone(), job.clone());
    super::super::arm_async::post_run(Box::new(move || {
        {
            let mut s = j.state.lock().unwrap_or_else(PoisonError::into_inner);
            if !matches!(*s, State::Queued) {
                return;
            }
            *s = State::Running;
        }
        let threads = super::push_threads();
        let par = |items: usize, f: &(dyn Fn(usize, usize) + Sync)| {
            super::par_run(true, threads.min(items).max(1), items, f)
        };
        let hash = std::panic::AssertUnwindSafe(|| e.hash_hot_early(runs, Some(&par)));
        let got = std::panic::catch_unwind(hash).ok();
        *j.state.lock().unwrap_or_else(PoisonError::into_inner) = State::Done(got);
        j.done.notify_all();
    }))
    .then_some(HotTicket(job))
}

impl HotTicket {
    /// The hashes, once they are there. `None` if the helper had not begun:
    /// the release does it sooner itself.
    pub(super) fn finish(self) -> Option<HotHashes> {
        let mut s = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        while matches!(*s, State::Running) {
            s = self.0.done.wait(s).unwrap_or_else(PoisonError::into_inner);
        }
        match std::mem::replace(&mut *s, State::Dropped) {
            State::Done(h) => h,
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::NonNull;
    use std::time::{Duration, Instant};
    use victory_mem::engine::{PageBytes, Protector};
    use victory_mem::guard::GuardOp;
    use victory_mem::{Backing, PAGE, PhysPage, PhysRange, Range, SectionId, SubmissionPlan};

    const BASE: u64 = 0x8_0000_0000;

    struct NoOs;
    impl Protector for NoOs {
        fn protect(&self, _: &[GuardOp]) {}
    }
    struct Bytes(usize);
    impl PageBytes for Bytes {
        fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<NonNull<u8>>])) {
            let at = |p: &PhysPage| NonNull::new((self.0 + p.page as usize * PAGE as usize) as _);
            f(&pages.iter().map(at).collect::<Vec<_>>());
        }
    }

    /// `n` pages with 3 units each that the title stores to every frame.
    struct Title {
        e: Arc<Engine>,
        mem: Vec<u8>,
        n: u32,
        frame: u32,
    }

    impl Title {
        fn new(n: u32) -> Title {
            let all = Range::new(BASE, u64::from(n) * PAGE);
            let e = Arc::new(Engine::new(all));
            e.set_protector(Box::new(NoOs));
            // No unit rests by the clock.
            e.guards.set_card_rest_us(0);
            let mem = vec![1u8; (u64::from(n) * PAGE) as usize];
            e.set_page_bytes(Box::new(Bytes(mem.as_ptr() as usize)));
            for p in 0..n {
                e.map(BASE + u64::from(p) * PAGE, Title::page(p));
            }
            let mut t = Title {
                e,
                mem,
                n,
                frame: 0,
            };
            while t.e.hot_early_runs().is_none() {
                assert!(t.frame < 60, "the units turn hot");
                t.stores();
                t.release(None);
            }
            t
        }

        fn page(p: u32) -> PhysPage {
            PhysPage {
                section: SectionId(1),
                page: p,
            }
        }

        /// The same bytes into every busy unit, a fault first if it is armed.
        fn stores(&self) {
            for p in 0..self.n {
                for u in 0..3u32 {
                    let armed = self.e.guards.tracked_units(Self::page(p));
                    if armed.is_some_and(|(_, a)| a & (1 << u) != 0) {
                        self.e.on_touch(Self::page(p), u * 4096, true);
                    }
                }
            }
        }

        /// A release up to the judge, with the hash of `ticket`.
        fn release(&mut self, ticket: Option<HotTicket>) -> SubmissionPlan {
            self.frame += 1;
            let hot = ticket.and_then(HotTicket::finish);
            self.e.set_hot_early(hot);
            let named = [Range::new(BASE, u64::from(self.n) * PAGE)];
            let mut plan = self.e.begin_submission_ex(self.frame, &named, false, true);
            let back: Vec<_> = plan
                .back
                .iter()
                .map(|&p| {
                    let page = p.page;
                    (p, Backing { block: 1, page })
                })
                .collect();
            self.e.backed_many(&back);
            self.e.arm(&plan);
            self.e.take_unkept(&mut plan);
            for r in &plan.push.runs {
                let at = r.page.page as usize * PAGE as usize + r.offset as usize;
                let pre = victory_mem::guard::GuardTable::hash_run(
                    *r,
                    &self.mem[at..at + r.len as usize],
                );
                self.e.guards.judge_prehashed(&[pre]);
            }
            plan
        }
    }

    fn holds(runs: &[PhysRange], page: u32, at: u32) -> bool {
        runs.iter()
            .any(|r| r.page.page == page && r.offset <= at && at < r.offset + r.len)
    }

    /// A store after the early hash is pushed by the next release; a carry
    /// that changed meanwhile is not judged by it. (That the verdicts are the
    /// pre-judge's own: `p99_an_early_hash_is_the_serial_one_exactly`.)
    #[test]
    fn vk_cpu_p99_a_store_after_the_early_hash_goes_with_the_next_release() {
        let mut t = Title::new(80);
        let started = |t: &Title| {
            let ticket = start(&t.e).expect("hot runs");
            while !matches!(*ticket.0.state.lock().unwrap(), State::Done(_)) {
                std::thread::yield_now();
            }
            ticket
        };
        let ticket = started(&t);
        t.mem[7 * PAGE as usize + 64] = 0xee;
        let plan = t.release(Some(ticket));
        assert!(holds(&plan.hot_kept, 7, 64), "by the bytes before it");
        let plan = t.release(None);
        assert!(holds(&plan.push.runs, 7, 64), "the next has it");
        // The section goes between the hash and the release.
        let ticket = started(&t);
        t.e.drop_section(SectionId(1));
        assert!(t.release(Some(ticket)).hot_kept.is_empty());
        // A ticket the helper has not come to is taken back.
        let (go, gate) = std::sync::mpsc::channel::<()>();
        let mut t = Title::new(80);
        super::super::super::arm_async::post_run(Box::new(move || {
            let _ = gate.recv();
        }));
        let ticket = start(&t.e).expect("hot runs");
        assert!(!t.release(Some(ticket)).hot_kept.is_empty());
        drop(go);
    }

    /// The submitting thread's time from the release's start to the end of
    /// `begin_submission`, with 300 us of other work first (the ring's DMA):
    /// the hash there against ahead. Release build, `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn vk_cpu_p99_bench_hot_early() {
        for n in [100u32, 340, 680] {
            for early in [false, true] {
                let mut t = Title::new(n);
                let mut us: Vec<f64> = Vec::new();
                while us.len() < 300 {
                    t.stores();
                    if t.e.hot_early_runs().is_none() {
                        t.release(None);
                        continue;
                    }
                    // Other work puts the bytes out of the near caches.
                    std::thread::sleep(Duration::from_micros(500));
                    let t0 = Instant::now();
                    let ticket = early.then(|| start(&t.e)).flatten();
                    while t0.elapsed() < Duration::from_micros(300) {
                        std::hint::spin_loop();
                    }
                    let hot = ticket.and_then(HotTicket::finish);
                    t.e.set_hot_early(hot);
                    let threads = super::super::push_threads();
                    let par = |items: usize, f: &(dyn Fn(usize, usize) + Sync)| {
                        super::super::par_run(true, threads.min(items).max(1), items, f)
                    };
                    let named = [Range::new(BASE, u64::from(n) * PAGE)];
                    t.frame += 1;
                    let mut plan =
                        t.e.begin_submission_opts(t.frame, &named, false, Some(&par));
                    us.push(t0.elapsed().as_secs_f64() * 1e6 - 300.0);
                    t.e.arm(&plan);
                    t.e.take_unkept(&mut plan);
                }
                us.sort_by(f64::total_cmp);
                println!(
                    "bench {:.1} MiB hot, early {early}: {:.0} us, p95 {:.0}, p99 {:.0}",
                    f64::from(n) * 12.0 / 1024.0,
                    us[150],
                    us[285],
                    us[297]
                );
            }
        }
    }
}
