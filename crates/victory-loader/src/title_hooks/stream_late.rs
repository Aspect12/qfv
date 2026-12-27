//! The title's streaming thread gets a processor when a pass of it is late.
//!
//! **What the thread does.** One thread of the title takes in everything that
//! was read from the disk: it places it, makes its textures, and frees what is
//! no longer wanted. Once in each pass over that work ([`TICK`]) it also looks
//! at which textures should be sharper and asks for their levels. So a road
//! that should be sharp waits for the end of the pass before anything at all is
//! read for it.
//!
//! **What goes wrong on a PC.** The title runs the thread below normal, under
//! a dozen job threads at `THREAD_PRIORITY_HIGHEST`. On a console it finds a
//! free core all the same. On a PC with six cores there is none in a drive, and
//! the thread stands ready without a processor for most of a pass. QFV's own
//! locks add to that: they lift the thread while it holds one and put it back
//! after (`victory_mem::ceiling`), and each time it is put back, a job thread
//! takes its processor. Measured on 12-25 (5600X, 4K, daytime drive): 60 passes
//! a second with nothing to load, 5 to 15 in the drive, and the longest of each
//! lap took 1 to 3 s. Hundreds of textures waited meanwhile, with room in the
//! title's pool and nothing on its way from the disk.
//!
//! **What this does.** A pass that has taken [`Tune::late`] is looked at by a
//! thread of ours ([`Watch`]):
//!
//! 1. Did the thread run for [`Tune::starved`] percent of the time all the
//!    same? Then the pass is long because there is much to do, and the thread
//!    is left alone (`busy_skip` in the log).
//! 2. If not, it is raised to [`Tune::prio`] for [`Tune::burst`] and then left
//!    at the title's level for [`Tune::rest`], over and over until the pass
//!    ends. The thread's share in the rests decides on the next burst.
//!
//! The level matches the recording threads and the title's job threads
//! (`THREAD_PRIORITY_HIGHEST`, +2): +1 is starved by the job threads on six
//! cores and leaves roads smeared (run 2929, 39% ran share), while +2 in 12 ms
//! bursts with 24 ms rests keeps roads sharp and cuts frame time against v0.4.1
//! (run 2930). v0.4.1 raised it to +2 from 60 ms on until the end of the pass;
//! that is `VICTORY_HOOK_STREAM_LATE_SMART=0`, which an in-run comparison can
//! flip.
//!
//! **Who sets the level.** Only the watching thread. The title's thread notes
//! where a pass ends and makes no system call for it. (It used to put its own
//! level back. That gave its processor away on the spot, so it stood ready
//! inside that call for 3.5 ms a frame.) So a burst outlives its pass by
//! [`STEP_US`] at most.
//!
//! **Beside `victory_mem::ceiling`.** While the thread holds one of our locks
//! it is at `THREAD_PRIORITY_TIME_CRITICAL`, and goes back to the level it had
//! before. The watching thread therefore leaves it alone at that level and
//! comes back a moment later, and looks once after each change whether such a
//! return has undone it.
//!
//! **What it costs.** The world that comes in time is drawn, and bringing it in
//! takes processor time that frames on six cores would have used
//! (`docs/title-hooks.md` has the figures). Dropped: the thread raised for as
//! long as there is anything to load, which costs more, and its mip pass alone
//! on a thread of ours, which made the slow frames slower.

use std::sync::OnceLock;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU32, AtomicU64,
    Ordering::{Relaxed, SeqCst},
};
use std::time::{Duration, Instant};

use super::{Class, Draft, Hook, Refused, title};

pub static HOOK: Hook = Hook {
    name: "stream-late",
    switch: "VICTORY_HOOK_STREAM_LATE",
    class: Class::Tier,
    what: "a late pass of the title's streaming thread gets a processor, in short bursts",
    plan,
    live: Some(&LIVE),
    report: Some(report),
};

static LIVE: AtomicBool = AtomicBool::new(true);

/// On unless `0`: [`Tune`] as the environment has it, else [`Tune::V041`]. An
/// in-run comparison flips it (`super::follow`).
pub(super) const SMART: (&str, &AtomicBool) = ("VICTORY_HOOK_STREAM_LATE_SMART", &IS_SMART);
static IS_SMART: AtomicBool = AtomicBool::new(true);

/// The streaming thread's own call of the pass over the mip lists, once in each
/// pass of its loop, and the function: `tick()`.
const TICK: (usize, [u8; 5]) = (0x259_324F, [0xE8, 0xAC, 0xF8, 0xC1, 0xFD]);
const TICK_FN: usize = 0x1B_2B00;

/// The longest sleep between two looks at the pass under way.
const LOOK_US: u64 = 8_000;
/// The same while the thread is raised, or is to be looked at again soon.
const STEP_US: u64 = 2_000;
/// The shortest sleep.
const LEAST_US: u64 = 500;
/// After a thread was found to need nothing, until it is asked again (where
/// there is no [`Tune::rest`] to go by).
const AGAIN_US: u64 = 24_000;
/// `THREAD_PRIORITY_TIME_CRITICAL`: the thread holds one of our locks
/// (`victory_mem::ceiling::TOP`).
const CEILING: i32 = 15;

/// When and how the thread is raised (times in µs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tune {
    /// How long a pass may take before it is late (`.._MS`).
    late: u64,
    /// The longest stretch at the raised level; 0: to the end of the pass
    /// (`.._BURST_MS`).
    burst: u64,
    /// At the title's level after it (`.._COOLDOWN_MS`).
    rest: u64,
    /// A thread that ran for this many percent of the time is not starved;
    /// 0: not asked (`.._STARVE_PCT`).
    starved: u64,
    /// The raised level (`.._PRIO`).
    prio: i32,
}

impl Tune {
    /// Half a frame raised, then a whole one not, at 40 frames a second.
    const DEFAULT: Tune = Tune {
        late: 80_000,
        burst: 12_000,
        rest: 24_000,
        starved: 30,
        prio: 2,
    };
    /// What v0.4.1 did.
    const V041: Tune = Tune {
        late: 60_000,
        burst: 0,
        rest: 0,
        starved: 0,
        prio: 2,
    };

    /// As `env` has it; what is not a number in its range counts as unset.
    fn read(env: &dyn Fn(&str) -> Option<String>) -> Tune {
        let number = |name: &str, range: std::ops::RangeInclusive<i64>| {
            env(&format!("VICTORY_HOOK_STREAM_LATE_{name}"))
                .and_then(|v| v.trim().parse::<i64>().ok())
                .filter(|v| range.contains(v))
        };
        let us = |name, least, or| {
            number(name, least..=60_000).map_or(or, |ms| ms.unsigned_abs() * 1000)
        };
        let d = Tune::DEFAULT;
        Tune {
            late: us("MS", 1, d.late),
            burst: us("BURST_MS", 0, d.burst),
            rest: us("COOLDOWN_MS", 0, d.rest),
            starved: number("STARVE_PCT", 0..=100).map_or(d.starved, i64::unsigned_abs),
            prio: number("PRIO", -2..=2).map_or(d.prio, |p| p as i32),
        }
    }

    fn now() -> Tune {
        static ASKED: OnceLock<Tune> = OnceLock::new();
        if IS_SMART.load(Relaxed) {
            *ASKED.get_or_init(|| Tune::read(&|name| std::env::var(name).ok()))
        } else {
            Tune::V041
        }
    }

    /// Whether a burst ends before its pass does.
    fn capped(&self) -> bool {
        self.burst != 0 && self.rest != 0
    }

    /// Until a thread that needed nothing is asked again.
    fn again(&self) -> u64 {
        if self.rest == 0 { AGAIN_US } else { self.rest }
    }
}

impl std::fmt::Display for Tune {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "after {} ms at {:+}", self.late / 1000, self.prio)?;
        if self.capped() {
            let (burst, rest) = (self.burst / 1000, self.rest / 1000);
            write!(f, ", {burst} ms and {rest} ms not")?;
        } else {
            write!(f, " to the end of the pass")?;
        }
        if self.starved != 0 {
            write!(f, ", if it ran less than {}%", self.starved)?;
        }
        Ok(())
    }
}

/// The pass the title's thread is in, as it notes it.
struct Pass {
    /// When it began (µs; 0: none yet).
    began: AtomicU64,
    /// It was raised, for some of the time at least.
    raised: AtomicBool,
}

impl Pass {
    const fn new() -> Pass {
        Pass {
            began: AtomicU64::new(0),
            raised: AtomicBool::new(false),
        }
    }

    /// On the title's thread: a pass ended, and the next one begins `now`. How
    /// long it took, and whether it was raised.
    fn next(&self, now: u64) -> (u64, bool) {
        let raised = self.raised.swap(false, SeqCst);
        let began = self.began.swap(now, SeqCst);
        let took = if began == 0 {
            0
        } else {
            now.saturating_sub(began)
        };
        (took, raised)
    }
}

/// A thread, as Windows has it.
trait Level {
    fn get(&self) -> Option<i32>;
    fn set(&self, level: i32) -> bool;
    /// How long it has run, and a clock of the same unit.
    fn ran(&self) -> Option<(u64, u64)>;
}

/// The thread while it is raised.
#[derive(Clone, Copy)]
struct Up {
    since: u64,
    prio: i32,
    /// The title's level for it.
    own: i32,
    from: Option<(u64, u64)>,
}

/// A change that a lock's end may undo: looked at once more, and again when
/// the pass has ended (its end is outside of every lock, so nothing from
/// before the change can undo it after that).
#[derive(Clone, Copy)]
struct Check {
    /// The level before it, and the one set.
    was: i32,
    set: i32,
    /// Not looked at yet.
    fresh: bool,
}

/// The watching thread's side: the only one that sets the level.
struct Watch<'a, T: Level> {
    thread: T,
    pass: &'a Pass,
    stats: &'a Stats,
    /// The pass it knows, by its beginning.
    seen: u64,
    up: Option<Up>,
    check: Option<Check>,
    /// What the thread had run when the stretch at its own level began.
    from: Option<(u64, u64)>,
    /// No burst before this time.
    rested: u64,
}

impl<'a, T: Level> Watch<'a, T> {
    fn new(thread: T, pass: &'a Pass, stats: &'a Stats) -> Self {
        Watch {
            thread,
            pass,
            stats,
            seen: 0,
            up: None,
            check: None,
            from: None,
            rested: 0,
        }
    }

    /// Looks at the pass under way, and raises the thread or puts it back if
    /// it is time. How long (µs) until the next look.
    fn look(&mut self, now: u64, on: bool, t: &Tune) -> u64 {
        let began = self.pass.began.load(SeqCst);
        let ended = began != self.seen;
        self.seen = began;
        if !(ended && self.up.is_some()) {
            self.settle(ended);
        }
        if let Some(up) = self.up {
            let left = if t.capped() {
                t.burst.saturating_sub(now.saturating_sub(up.since))
            } else {
                u64::MAX
            };
            if on && !ended && left != 0 && t.prio == up.prio {
                return left.clamp(LEAST_US, STEP_US);
            }
            if !self.lower(up, now) {
                return STEP_US;
            }
            if on && !ended && left == 0 {
                self.stats.capped.fetch_add(1, Relaxed);
            }
            self.rested = now + t.rest;
        } else if ended && on {
            self.from = self.thread.ran();
        }
        if !on || began == 0 {
            return LOOK_US;
        }
        let due = (began + t.late).max(self.rested);
        if now < due {
            return (due - now).clamp(LEAST_US, LOOK_US);
        }
        self.late(now, t)
    }

    /// The pass is late, and the thread at its own level.
    fn late(&mut self, now: u64, t: &Tune) -> u64 {
        if t.starved != 0
            && let Some(share) = share(self.from, self.thread.ran())
        {
            self.stats.asked.fetch_add(1, Relaxed);
            self.stats.share.fetch_add(share, Relaxed);
            if share >= t.starved {
                self.stats.busy.fetch_add(1, Relaxed);
                return self.later(now, t);
            }
        }
        // Undone long after it was looked at: that level is not the title's.
        if let Some(c) = &mut self.check {
            c.fresh = true;
            self.settle(false);
        }
        let own = match self.thread.get() {
            // It holds a lock of ours, and has a processor if there is any.
            Some(CEILING) => {
                self.stats.held.fetch_add(1, Relaxed);
                return STEP_US;
            }
            Some(own) if own < t.prio => own,
            _ => return self.later(now, t),
        };
        if !self.set(t.prio) {
            return self.later(now, t);
        }
        self.check = Some(Check {
            was: own,
            set: t.prio,
            fresh: true,
        });
        self.up = Some(Up {
            since: now,
            prio: t.prio,
            own,
            from: self.thread.ran(),
        });
        self.pass.raised.store(true, SeqCst);
        self.stats.boosts.fetch_add(1, Relaxed);
        self.stats.own.store(own, Relaxed);
        self.stats.prio.store(t.prio, Relaxed);
        STEP_US
    }

    /// It needs nothing now: asked again after a while, by what it runs until
    /// then.
    fn later(&mut self, now: u64, t: &Tune) -> u64 {
        self.from = self.thread.ran();
        self.rested = now + t.again();
        t.again().clamp(LEAST_US, LOOK_US)
    }

    /// The title's level again, unless the title has set another meanwhile.
    /// `false`: not now, the thread holds a lock of ours.
    fn lower(&mut self, up: Up, now: u64) -> bool {
        match self.thread.get() {
            Some(CEILING) => {
                self.stats.held.fetch_add(1, Relaxed);
                return false;
            }
            Some(l) if l == up.prio => {
                if !self.set(up.own) {
                    return false;
                }
                self.check = Some(Check {
                    was: up.prio,
                    set: up.own,
                    fresh: true,
                });
            }
            _ => self.check = None,
        }
        let ran = self.thread.ran();
        let took = now.saturating_sub(up.since);
        self.stats.up_us.fetch_add(took, Relaxed);
        if let Some(share) = share(up.from, ran) {
            self.stats.ran_us.fetch_add(took * share / 100, Relaxed);
        }
        self.up = None;
        self.from = ran;
        true
    }

    /// Sets the last change again if the end of a lock has undone it.
    fn settle(&mut self, ended: bool) {
        let Some(c) = &mut self.check else { return };
        if !c.fresh && !ended {
            return;
        }
        c.fresh = true;
        let (was, set) = (c.was, c.set);
        match self.thread.get() {
            Some(CEILING) => {}
            Some(l) if l == was => {
                self.stats.undone.fetch_add(1, Relaxed);
                self.set(set);
            }
            _ if ended => self.check = None,
            _ => c.fresh = false,
        }
    }

    fn set(&self, level: i32) -> bool {
        self.stats.sets.fetch_add(1, Relaxed);
        self.thread.set(level)
    }
}

/// The percentage of the time from `a` to `b` that the thread ran.
fn share(a: Option<(u64, u64)>, b: Option<(u64, u64)>) -> Option<u64> {
    let ((ran_a, at_a), (ran_b, at_b)) = (a?, b?);
    let all = at_b.checked_sub(at_a).filter(|t| *t != 0)?;
    let ran = u128::from(ran_b.saturating_sub(ran_a));
    Some((ran * 100 / u128::from(all)).min(100) as u64)
}

/// What the watching thread did since the last line.
struct Stats {
    boosts: AtomicU32,
    /// Time raised, and what the thread ran of it (µs).
    up_us: AtomicU64,
    ran_us: AtomicU64,
    /// Bursts that ended before their pass.
    capped: AtomicU32,
    /// Late, but the thread had run enough.
    busy: AtomicU32,
    /// Times a late thread's share was asked for, and the sum of the shares.
    asked: AtomicU64,
    share: AtomicU64,
    /// Put off, since the thread held a lock of ours.
    held: AtomicU32,
    /// Changes that a lock's end had undone.
    undone: AtomicU32,
    /// Calls that set a level.
    sets: AtomicU32,
    /// The last boost's levels: the title's, and the one it was raised to.
    own: AtomicI32,
    prio: AtomicI32,
}

static STATS: Stats = Stats::new();

impl Stats {
    const fn new() -> Stats {
        Stats {
            boosts: AtomicU32::new(0),
            up_us: AtomicU64::new(0),
            ran_us: AtomicU64::new(0),
            capped: AtomicU32::new(0),
            busy: AtomicU32::new(0),
            asked: AtomicU64::new(0),
            share: AtomicU64::new(0),
            held: AtomicU32::new(0),
            undone: AtomicU32::new(0),
            sets: AtomicU32::new(0),
            own: AtomicI32::new(0),
            prio: AtomicI32::new(0),
        }
    }

    /// The figures, which then start again.
    fn take(&self) -> String {
        let n = |a: &AtomicU32| a.swap(0, Relaxed);
        let ms = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / 1000.0;
        let boosts = n(&self.boosts);
        let level = if boosts == 0 {
            String::new()
        } else {
            let (own, prio) = (self.own.load(Relaxed), self.prio.load(Relaxed));
            format!(" prio={own:+}->{prio:+}")
        };
        let (asked, share) = (self.asked.swap(0, Relaxed), self.share.swap(0, Relaxed));
        let share = share
            .checked_div(asked)
            .map_or_else(|| "-".into(), |s| format!("{s}%"));
        format!(
            "boosts={boosts}{level} boosted={:.0} ms (ran {:.0}) burst_capped={} busy_skip={} ran_when_late={share} held={} undone={} sets={}",
            ms(&self.up_us),
            ms(&self.ran_us),
            n(&self.capped),
            n(&self.busy),
            n(&self.held),
            n(&self.undone),
            n(&self.sets),
        )
    }
}

/// Upper edges (ms) of the passes' buckets; one more beyond the last.
const EDGES_MS: [u64; 9] = [4, 8, 16, 33, 66, 133, 266, 533, 1066];

/// Passes since the last line.
struct Passes {
    buckets: [AtomicU64; EDGES_MS.len() + 1],
    us: AtomicU64,
    /// The sum of the squares (ms²): a texture that is wanted at any time
    /// waits half of this over the time for the end of the pass.
    square: AtomicU64,
    most: AtomicU64,
    raised: AtomicU32,
}

static PASSES: Passes = Passes::new();

impl Passes {
    const fn new() -> Passes {
        Passes {
            buckets: [const { AtomicU64::new(0) }; EDGES_MS.len() + 1],
            us: AtomicU64::new(0),
            square: AtomicU64::new(0),
            most: AtomicU64::new(0),
            raised: AtomicU32::new(0),
        }
    }

    fn add(&self, us: u64, raised: bool) {
        let at = EDGES_MS.partition_point(|e| *e <= us / 1000);
        self.buckets[at].fetch_add(1, Relaxed);
        self.us.fetch_add(us, Relaxed);
        self.square
            .fetch_add((us / 100) * (us / 100) / 100, Relaxed);
        self.most.fetch_max(us, Relaxed);
        self.raised.fetch_add(u32::from(raised), Relaxed);
    }

    /// The figures, which then start again.
    fn take(&self) -> String {
        let n: Vec<u64> = self.buckets.iter().map(|b| b.swap(0, Relaxed)).collect();
        let all: u64 = n.iter().sum();
        let ms = self.us.swap(0, Relaxed) as f64 / 1000.0;
        let square = self.square.swap(0, Relaxed) as f64;
        let most = self.most.swap(0, Relaxed) / 1000;
        let raised = self.raised.swap(0, Relaxed);
        if all == 0 || ms == 0.0 {
            return "no pass".into();
        }
        let edge = |pct: u64| {
            let mut seen = 0;
            let at = n.iter().position(|c| {
                seen += c;
                seen * 100 >= all * pct
            });
            match at.and_then(|i| EDGES_MS.get(i)) {
                Some(e) => format!("<={e}"),
                None => format!(">{}", EDGES_MS[EDGES_MS.len() - 1]),
            }
        };
        format!(
            "passes={all} mean/p50/p90/max={:.1}/{}/{}/{most} ms, late and raised={raised}, a texture waits {:.0} ms",
            ms / all as f64,
            edge(50),
            edge(90),
            square / ms / 2.0
        )
    }
}

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    let hook = tick as *const () as usize;
    d.retarget("the streaming thread's mip pass", TICK.0, TICK.1, hook)?;
    let smart = std::env::var(SMART.0).map_or(true, |v| !super::is_off(&v));
    IS_SMART.store(smart, Relaxed);
    Ok(Tune::now().to_string())
}

fn report() -> String {
    format!("{}; {}", PASSES.take(), STATS.take())
}

fn micros() -> u64 {
    static BEGAN: OnceLock<Instant> = OnceLock::new();
    // Never 0, which is "no pass".
    BEGAN.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
}

/// In place of the streaming thread's call of `tick()`: runs it, and ends the
/// pass.
extern "win64" fn tick() {
    // SAFETY: the title's own function, called as it was called here.
    let run: extern "win64" fn() = unsafe { std::mem::transmute(title(TICK_FN)) };
    run();
    static PASS: Pass = Pass::new();
    let (took, raised) = PASS.next(micros());
    if took != 0 {
        PASSES.add(took, raised);
    }
    static WATCH: std::sync::Once = std::sync::Once::new();
    WATCH.call_once(|| {
        let Some(thread) = os::Thread::this() else {
            return;
        };
        let _ = std::thread::Builder::new()
            .name("stream-late".into())
            .spawn(move || {
                os::watch_level();
                let mut watch = Watch::new(thread, &PASS, &STATS);
                loop {
                    let wait = watch.look(micros(), LIVE.load(Relaxed), &Tune::now());
                    std::thread::sleep(Duration::from_micros(wait));
                }
            });
    });
}

#[cfg(windows)]
mod os {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetCurrentThreadId, GetThreadPriority, OpenThread, SetThreadPriority,
        THREAD_PRIORITY_TIME_CRITICAL, THREAD_QUERY_INFORMATION, THREAD_SET_INFORMATION,
    };

    // By hand: its feature of `windows-sys` is not one of this crate's.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
    }

    /// A handle of a thread that lives as long as the title; never closed.
    pub struct Thread(usize);

    impl Thread {
        /// The calling thread.
        pub fn this() -> Option<Thread> {
            // SAFETY: opens the calling thread by its number.
            let h = unsafe {
                OpenThread(
                    THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION,
                    0,
                    GetCurrentThreadId(),
                )
            };
            (!h.is_null()).then_some(Thread(h as usize))
        }
    }

    impl super::Level for Thread {
        fn get(&self) -> Option<i32> {
            // SAFETY: an open thread handle.
            let p = unsafe { GetThreadPriority(self.0 as _) };
            // `THREAD_PRIORITY_ERROR_RETURN`.
            (p != i32::MAX).then_some(p)
        }

        fn set(&self, level: i32) -> bool {
            // SAFETY: as above.
            unsafe { SetThreadPriority(self.0 as _, level) != 0 }
        }

        /// In cycles of the time stamp counter, which Windows counts a
        /// thread's time in (`GetThreadTimes` moves in ticks of 15.6 ms).
        fn ran(&self) -> Option<(u64, u64)> {
            let mut cycles = 0;
            // SAFETY: an open thread handle, and a number to fill.
            let ok = unsafe { QueryThreadCycleTime(self.0 as _, &mut cycles) } != 0;
            // SAFETY: every x86-64 processor has the counter.
            ok.then(|| (cycles, unsafe { core::arch::x86_64::_rdtsc() }))
        }
    }

    /// The watching thread sleeps nearly always, and has to run when no
    /// processor is free.
    pub fn watch_level() {
        // SAFETY: the pseudo handle of the calling thread.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) };
    }
}

/// Elsewhere there is no title to stream.
#[cfg(not(windows))]
mod os {
    pub struct Thread;

    impl Thread {
        pub fn this() -> Option<Thread> {
            None
        }
    }

    impl super::Level for Thread {
        fn get(&self) -> Option<i32> {
            None
        }

        fn set(&self, _: i32) -> bool {
            false
        }

        fn ran(&self) -> Option<(u64, u64)> {
            None
        }
    }

    pub fn watch_level() {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    /// A thread that is only numbers, and every level set.
    struct Fake {
        level: Cell<i32>,
        ran: Cell<Option<(u64, u64)>>,
        gets: Cell<u32>,
        sets: RefCell<Vec<i32>>,
    }

    impl Level for &Fake {
        fn get(&self) -> Option<i32> {
            self.gets.set(self.gets.get() + 1);
            Some(self.level.get())
        }

        fn set(&self, level: i32) -> bool {
            assert_ne!(self.level.get(), level, "a call that changes nothing");
            assert_ne!(self.level.get(), CEILING, "it holds a lock");
            self.level.set(level);
            self.sets.borrow_mut().push(level);
            true
        }

        fn ran(&self) -> Option<(u64, u64)> {
            self.ran.get()
        }
    }

    struct Rig {
        thread: Fake,
        pass: Pass,
        stats: Stats,
    }

    impl Rig {
        fn new(level: i32) -> Rig {
            Rig {
                thread: Fake {
                    level: Cell::new(level),
                    ran: Cell::new(Some((0, 0))),
                    gets: Cell::new(0),
                    sets: RefCell::default(),
                },
                pass: Pass::new(),
                stats: Stats::new(),
            }
        }

        fn watch(&self) -> Watch<'_, &Fake> {
            Watch::new(&self.thread, &self.pass, &self.stats)
        }

        /// `us` go by, of which the thread runs `pct` percent.
        fn run(&self, us: u64, pct: u64) {
            let (ran, at) = self.thread.ran.get().unwrap();
            self.thread.ran.set(Some((ran + us * pct / 100, at + us)));
        }

        /// Looks every millisecond from `from` to before `to` (ms); how many
        /// of them the thread was raised for.
        fn drive(&self, w: &mut Watch<&Fake>, from: u64, to: u64, pct: u64, t: &Tune) -> u64 {
            (from..to)
                .filter(|ms| {
                    w.look(ms * 1000, true, t);
                    self.run(1000, pct);
                    w.up.is_some()
                })
                .count() as u64
        }

        fn sets(&self) -> Vec<i32> {
            self.thread.sets.take()
        }
    }

    const T: Tune = Tune::DEFAULT;

    #[test]
    fn a_starved_pass_is_raised_in_bursts_with_rests_between() {
        let r = Rig::new(-1);
        let w = &mut r.watch();
        assert_eq!(w.look(500, true, &T), LOOK_US, "no pass yet");
        assert_eq!(r.pass.next(1000), (0, false));
        assert_eq!(r.drive(w, 1, 81, 5, &T), 0);
        assert_eq!(r.thread.gets.get(), 0, "no call for a pass in time");
        // 12 ms of every 36.
        assert_eq!(r.drive(w, 81, 93, 5, &T), 12);
        assert_eq!(r.drive(w, 93, 117, 5, &T), 0);
        assert_eq!(r.drive(w, 117, 129, 5, &T), 12);
        assert_eq!(r.drive(w, 129, 153, 5, &T), 0);
        assert_eq!(r.sets(), [2, -1, 2, -1]);
        assert_eq!(r.pass.next(153_000), (152_000, true));
        assert_eq!(r.pass.next(154_000), (1000, false));
        assert_eq!(
            r.stats.take(),
            "boosts=2 prio=-1->+2 boosted=24 ms (ran 1) burst_capped=2 busy_skip=0 ran_when_late=5% held=0 undone=0 sets=4"
        );
        assert_eq!(
            r.stats.take(),
            "boosts=0 boosted=0 ms (ran 0) burst_capped=0 busy_skip=0 ran_when_late=- held=0 undone=0 sets=0"
        );
    }

    #[test]
    fn a_thread_that_runs_enough_is_left_alone_until_it_starves() {
        let r = Rig::new(-1);
        let w = &mut r.watch();
        r.pass.next(1000);
        assert_eq!(r.drive(w, 1, 200, 30, &T), 0);
        assert!(r.stats.busy.load(Relaxed) >= 4);
        assert_eq!((r.thread.gets.get(), r.sets()), (0, vec![]));
        // From here on it gets nothing: seen after two rests at most.
        assert!(r.drive(w, 200, 260, 0, &T) >= 12);
        // Not asked with 0, nor where Windows does not say.
        for (starved, ran) in [(0, Some((0, 0))), (30, None)] {
            let r = Rig::new(-1);
            r.thread.ran.set(ran);
            let w = &mut r.watch();
            let t = Tune { starved, ..T };
            r.pass.next(1000);
            w.look(1000, true, &t);
            if ran.is_some() {
                r.run(80_000, 100);
            }
            w.look(81_000, true, &t);
            assert_eq!(r.sets(), [2]);
        }
    }

    #[test]
    fn a_rest_is_judged_by_itself() {
        let r = Rig::new(-1);
        let w = &mut r.watch();
        r.pass.next(1000);
        r.drive(w, 1, 81, 0, &T);
        // All of the burst, which does not count, then none of the rest.
        assert_eq!(r.drive(w, 81, 93, 100, &T), 12);
        assert_eq!(r.drive(w, 93, 117, 0, &T), 0);
        assert_eq!(r.drive(w, 117, 129, 100, &T), 12);
        // Half of the rest: enough.
        assert_eq!(r.drive(w, 129, 170, 50, &T), 0);
        assert_eq!(r.stats.ran_us.load(Relaxed), 24_000);
    }

    #[test]
    fn a_pass_that_ends_in_a_burst_ends_it() {
        let r = Rig::new(-1);
        let w = &mut r.watch();
        r.pass.next(1000);
        assert_eq!(r.drive(w, 1, 85, 0, &T), 4);
        assert_eq!(r.pass.next(84_500), (83_500, true));
        assert_eq!(r.sets(), [2], "nothing on the title's thread");
        w.look(85_000, true, &T);
        assert_eq!(r.sets(), [-1]);
        assert_eq!(r.stats.capped.load(Relaxed), 0);
        // The new pass is late by its own beginning.
        assert_eq!(r.drive(w, 86, 164, 0, &T), 0);
        assert_eq!(r.drive(w, 164, 170, 0, &T), 5);
        // Short passes one after another: no burst.
        r.pass.next(170_000);
        r.drive(w, 170, 171, 0, &T);
        r.sets();
        for ms in (171..900).step_by(50) {
            r.pass.next(ms * 1000);
            assert_eq!(r.drive(w, ms, ms + 50, 0, &T), 0);
        }
        assert_eq!(r.sets(), []);
    }

    #[test]
    fn without_a_cap_it_stays_raised_to_the_end_as_in_v0_4_1() {
        let t = Tune::V041;
        for t in [t, Tune { burst: 5000, ..t }, Tune { rest: 5000, ..t }] {
            let r = Rig::new(-1);
            let w = &mut r.watch();
            r.pass.next(1000);
            assert_eq!(r.drive(w, 1, 61, 100, &t), 0);
            assert_eq!(r.drive(w, 61, 2000, 100, &t), 1939);
            r.pass.next(2_000_000);
            assert_eq!(r.drive(w, 2000, 2060, 100, &t), 0);
            assert_eq!(r.sets(), [2, -1]);
        }
    }

    #[test]
    fn off_puts_the_level_back_and_on_begins_again() {
        let r = Rig::new(-1);
        let w = &mut r.watch();
        let low = Tune { prio: 1, ..T };
        r.pass.next(1000);
        assert_eq!(r.drive(w, 1, 83, 0, &low), 2);
        for ms in 83..120 {
            assert_eq!(w.look(ms * 1000, false, &low), LOOK_US);
        }
        assert_eq!(r.sets(), [1, -1]);
        w.look(120_000, true, &low);
        assert_eq!(r.sets(), [1], "the pass is still late");
        // The other tuning, in the middle of a burst.
        w.look(121_000, true, &Tune::V041);
        assert_eq!(r.sets(), [-1, 2]);
        w.look(122_000, true, &low);
        assert_eq!(r.sets(), [-1]);
    }

    #[test]
    fn a_thread_that_holds_a_lock_is_not_touched() {
        let r = Rig::new(CEILING);
        let w = &mut r.watch();
        r.pass.next(1000);
        assert_eq!(r.drive(w, 1, 90, 0, &T), 0);
        r.thread.level.set(-1);
        assert_eq!(r.drive(w, 90, 95, 0, &T), 5);
        // The burst's end finds it in a lock, which gives back the level that
        // the thread had when it took it.
        r.thread.level.set(CEILING);
        assert_eq!(r.drive(w, 95, 110, 0, &T), 15);
        assert_eq!(r.sets(), [2]);
        r.thread.level.set(2);
        assert_eq!(r.drive(w, 110, 134, 0, &T), 0);
        assert_eq!(r.sets(), [-1]);
        assert!(r.stats.held.load(Relaxed) > 0);
    }

    #[test]
    fn a_change_that_a_lock_undoes_is_made_again() {
        let r = Rig::new(-1);
        let w = &mut r.watch();
        r.pass.next(1000);
        assert_eq!(r.drive(w, 1, 82, 0, &T), 1);
        // The lock was asked for just before the thread was raised.
        r.thread.level.set(CEILING);
        w.look(82_000, true, &T);
        r.thread.level.set(-1);
        w.look(83_000, true, &T);
        assert_eq!(r.sets(), [2, 2]);
        w.look(84_000, true, &T);
        let gets = r.thread.gets.get();
        r.drive(w, 85, 93, 0, &T);
        assert_eq!(r.thread.gets.get(), gets, "looked at once more, no more");
        // And just before it was put back.
        w.look(93_000, true, &T);
        r.thread.level.set(2);
        w.look(94_000, true, &T);
        assert_eq!(r.sets(), [-1, -1]);
        assert_eq!(r.stats.undone.load(Relaxed), 2);
    }

    #[test]
    fn a_level_undone_late_does_not_pass_for_the_titles() {
        // The thread lost its processor between asking for its level and
        // raising itself for a lock, and got it back long after.
        for end in [false, true] {
            let r = Rig::new(-1);
            let w = &mut r.watch();
            r.pass.next(1000);
            r.drive(w, 1, 100, 0, &T);
            assert_eq!(r.sets(), [2, -1]);
            r.thread.level.set(2);
            if end {
                r.pass.next(100_000);
                r.drive(w, 100, 102, 0, &T);
                assert_eq!(r.sets(), [-1]);
                assert!(w.check.is_some());
                r.pass.next(102_000);
                r.drive(w, 102, 103, 0, &T);
                assert!(w.check.is_none(), "nothing can undo it now");
            } else {
                r.drive(w, 100, 130, 0, &T);
                assert_eq!(r.sets(), [-1, 2, -1]);
            }
            assert_eq!(r.thread.level.get(), -1);
        }
    }

    #[test]
    fn a_level_the_title_sets_stays_and_a_high_thread_is_left_alone() {
        let r = Rig::new(-1);
        let w = &mut r.watch();
        r.pass.next(1000);
        assert_eq!(r.drive(w, 1, 85, 0, &T), 4);
        r.thread.level.set(0);
        assert_eq!(r.drive(w, 85, 117, 0, &T), 8);
        assert_eq!((r.thread.level.get(), r.sets()), (0, vec![2]));
        // And it is the one it goes back to.
        r.drive(w, 117, 130, 0, &T);
        assert_eq!(r.sets(), [2, 0]);
        for level in [T.prio, 2] {
            let r = Rig::new(level);
            r.pass.next(1000);
            assert_eq!(r.drive(&mut r.watch(), 1, 900, 0, &T), 0);
            assert_eq!(r.sets(), []);
        }
    }

    #[test]
    fn the_sleeps_meet_the_times() {
        let r = Rig::new(-1);
        let w = &mut r.watch();
        r.pass.next(1000);
        // By its own sleeps alone, with a thread that gets nothing.
        let (mut now, mut raised) = (1000, Vec::new());
        while now < 160_000 {
            let was = w.up.is_some();
            let wait = w.look(now, true, &T);
            assert!((LEAST_US..=LOOK_US).contains(&wait));
            if w.up.is_some() != was {
                raised.push(now);
            }
            now += wait;
            r.run(wait, 0);
        }
        assert_eq!(raised, [81_000, 93_000, 117_000, 129_000, 153_000]);
    }

    #[test]
    fn the_switches_are_read_and_nonsense_is_left_out() {
        let read = |set: &[(&str, &str)]| {
            Tune::read(&|name| {
                let name = name.strip_prefix("VICTORY_HOOK_STREAM_LATE_")?;
                let (_, v) = set.iter().find(|(n, _)| *n == name)?;
                Some((*v).to_owned())
            })
        };
        assert_eq!(read(&[]), T);
        assert_eq!(
            T.to_string(),
            "after 80 ms at +2, 12 ms and 24 ms not, if it ran less than 30%"
        );
        let old = [
            ("MS", "60"),
            ("BURST_MS", " 0 "),
            ("COOLDOWN_MS", "0"),
            ("STARVE_PCT", "0"),
            ("PRIO", "2"),
        ];
        assert_eq!(read(&old), Tune::V041);
        assert_eq!(
            Tune::V041.to_string(),
            "after 60 ms at +2 to the end of the pass"
        );
        assert_eq!(read(&[("PRIO", "-1")]).prio, -1);
        let bad = [
            ("MS", "0"),
            ("BURST_MS", "-3"),
            ("COOLDOWN_MS", "x"),
            ("STARVE_PCT", "101"),
            ("PRIO", "15"),
        ];
        assert_eq!(read(&bad), T);
    }

    #[cfg(windows)]
    #[test]
    fn windows_sets_the_level_and_counts_the_time() {
        std::thread::spawn(|| {
            let t = os::Thread::this().unwrap();
            let own = t.get().unwrap();
            assert!(t.set(1) && t.get() == Some(1));
            assert!(t.set(own) && t.get() == Some(own));
            // (Wine has no cycles to tell.)
            let from = t.ran();
            let began = Instant::now();
            while began.elapsed() < Duration::from_millis(20) {
                std::hint::spin_loop();
            }
            if let Some(share) = share(from, t.ran()) {
                assert!(share <= 100);
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn the_figures_are_of_the_passes_since_the_last_line() {
        let p = Passes::new();
        assert_eq!(p.take(), "no pass");
        for _ in 0..9 {
            p.add(10_000, false);
        }
        p.add(910_000, true);
        // 90 ms in short passes and 910 in one: 414.5, to the even one.
        assert_eq!(
            p.take(),
            "passes=10 mean/p50/p90/max=100.0/<=16/<=16/910 ms, late and raised=1, a texture waits 414 ms"
        );
        assert_eq!(p.take(), "no pass");
    }
}
