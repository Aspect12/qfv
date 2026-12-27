//! `VICTORY_VK_RECLAIM_ASYNC` (on; `=0` / `off`): the budget reclaim's scans
//! and its look at the WDDM budget run on a thread of their own.
//!
//! **Why.** The reclaim runs in a release's memory half, on `vk-pipe-submit`
//! with the submitter's lock held. Four times a second while the card is over
//! the high mark it looked up every backed page (some 45,000 for 3 GB) in one
//! hold of the page table's lock, and made a DXGI factory to ask for the
//! budget. In a 93-minute session (12-25) that was 1,517 times, each in the
//! middle of a frame.
//!
//! **How.** The release leaves the scan here and goes on; a later release
//! takes what it found ([`Slot`]). The scan holds the page table's lock for a
//! few hundred pages at a time (`victory_mem::Walk::Pieces`). What it found
//! may be out of date by then, as the pages of a chunked scan always could:
//! each page is checked again in the hold of the lock that takes it.

use std::sync::mpsc::{Sender, channel};
use std::sync::{Mutex, OnceLock, PoisonError};

use victory_mem::Walk;

/// The switch. Tests drive a release at a time and look at what it did: their
/// scans run in place.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    !cfg!(test) && *ON.get_or_init(|| super::unless_off("VICTORY_VK_RECLAIM_ASYNC"))
}

/// `VICTORY_VK_RECLAIM_REST` (on; `=0` off): the ms from a scan that found
/// `found` pages, of the `want` it was asked for, to the next. `tight`: the card
/// is so full that every page counts.
///
/// **Why** (run 2922: 1.6 to 2.3 ms a frame of `vk-reclaim-scan`). A scan walks
/// every backed page, some 45,000, whatever it finds: 5 to 12 ms of a processor
/// (`vk_cpu_p99_bench_reclaim_scan`). One that found nothing
/// rested for a second, one that found three pages was made again in 250 ms.
/// Fewer than a quarter of the pages asked for means that nothing else is cold
/// yet. With room on the card a page is cold after 600 frames: the next ones
/// are as good 750 ms later.
pub(super) fn rest_ms(found: usize, want: usize, tight: bool) -> u64 {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| super::unless_off("VICTORY_VK_RECLAIM_REST"));
    if found == 0 || (on && !tight && found < want / 4) {
        1000
    } else {
        250
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// Hands `job` to the scan thread, or back if there is none.
fn post(job: Job) -> Result<(), Job> {
    static TX: OnceLock<Option<Sender<Job>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = channel::<Job>();
        std::thread::Builder::new()
            .name("vk-reclaim-scan".into())
            .spawn(move || {
                for job in rx {
                    // A job that panics is lost, the thread is not.
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                }
            })
            .ok()
            .map(|_| tx)
    });
    match tx {
        Some(tx) => tx.send(job).map_err(|e| e.0),
        None => Err(job),
    }
}

enum State<T> {
    Idle,
    Running,
    Done(T),
}

/// One kind of scan: at most one at a time, its result kept until taken.
pub(super) struct Slot<T>(Mutex<State<T>>);

/// What [`Slot::take`] found.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Taken<T> {
    /// No scan was asked for.
    Idle,
    /// It is not done yet.
    Running,
    Done(T),
}

impl<T: Send + 'static> Slot<T> {
    pub(super) const fn new() -> Self {
        Slot(Mutex::new(State::Idle))
    }

    fn set(&self, to: State<T>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = to;
    }

    /// The finished scan's result, once.
    pub(super) fn take(&self) -> Taken<T> {
        let mut s = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        match std::mem::replace(&mut *s, State::Idle) {
            State::Idle => Taken::Idle,
            State::Running => {
                *s = State::Running;
                Taken::Running
            }
            State::Done(t) => Taken::Done(t),
        }
    }

    /// Makes the scan: in the background if `background`, else here. The
    /// slot must be idle.
    pub(super) fn start(
        &'static self,
        background: bool,
        scan: impl FnOnce(Walk) -> T + Send + 'static,
    ) {
        if !background {
            let found = scan(Walk::Whole);
            self.set(State::Done(found));
            return;
        }
        self.set(State::Running);
        let job = Box::new(move || {
            // One that panics leaves the slot idle: the next is asked for as
            // usual.
            let scan = std::panic::AssertUnwindSafe(|| scan(Walk::Pieces));
            self.set(match std::panic::catch_unwind(scan) {
                Ok(found) => State::Done(found),
                Err(_) => State::Idle,
            });
        });
        if let Err(job) = post(job) {
            job();
        }
    }
}

/// Reads the WDDM budget again (`mem::refresh_os_budget`) in the background.
pub(super) fn refresh_budget(luid: [u8; 8]) {
    if let Err(job) = post(Box::new(move || crate::mem::refresh_os_budget(luid))) {
        job();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_reclaim_a_scan_that_found_little_rests() {
        for tight in [false, true] {
            assert_eq!(rest_ms(0, 2048, tight), 1000);
            assert_eq!(rest_ms(512, 2048, tight), 250);
            assert_eq!(rest_ms(1, 1, tight), 250, "all it was asked for");
        }
        assert_eq!(rest_ms(511, 2048, false), 1000);
        assert_eq!(rest_ms(511, 2048, true), 250, "a full card looks again");
    }

    #[test]
    fn vk_cpu_reclaim_scan_is_taken_once_wherever_it_ran() {
        static HERE: Slot<u32> = Slot::new();
        assert_eq!(HERE.take(), Taken::Idle);
        HERE.start(false, |walk| {
            assert_eq!(walk, Walk::Whole);
            7
        });
        assert_eq!(HERE.take(), Taken::Done(7));
        assert_eq!(HERE.take(), Taken::Idle);

        static THERE: Slot<Option<String>> = Slot::new();
        let (go, wait) = channel::<()>();
        THERE.start(true, move |walk| {
            assert_eq!(walk, Walk::Pieces);
            wait.recv().unwrap();
            std::thread::current().name().map(String::from)
        });
        assert_eq!(THERE.take(), Taken::Running, "the caller goes on");
        assert_eq!(THERE.take(), Taken::Running, "and it still runs");
        go.send(()).unwrap();
        let name = loop {
            match THERE.take() {
                Taken::Done(name) => break name,
                Taken::Running => std::thread::yield_now(),
                Taken::Idle => panic!("the result is lost"),
            }
        };
        assert_eq!(name.as_deref(), Some("vk-reclaim-scan"));
    }
}
