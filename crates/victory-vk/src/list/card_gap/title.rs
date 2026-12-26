//! What the title's threads did in our calls through the timeline's window.
//!
//! `sub:idle_wait_title` ([`super::sub`]) says that no job was pushed while the
//! card stood dry, and not why. The spans here are of every thread of the
//! title that comes into one of our calls. The report takes each stretch in
//! which the card was dry and the submit thread without a job, finds the thread
//! whose push ended it, and says what that thread did in it:
//!
//! - `title:fence_wait`: asleep on a fence value; `title:event_wait`: from its
//!   `SetEventOnCompletion` to our setting of the event (it may do other things
//!   meanwhile).
//! - `title:pipe_wait`: waiting for `vk-pipe-submit`; `title:co_wait`: for the
//!   lock around the parked lists, which another thread's flush holds.
//! - `title:sync_heaps`: the descriptor sync before a flush; `title:submit`,
//!   `title:present`: the rest of those calls.
//! - `title:xmem_remap`: a mapping call; `title:fault_burst`: our handler for
//!   accesses to guarded pages.
//! - `title:dstorage_wait`: it polls a DirectStorage status that is not done,
//!   or waits for room in a queue or for the scheduler's lock.
//! - `title:record`: between the `Reset` of a list and its `Close`. Its own
//!   line says how much of that time the recording threads had a processor, by
//!   list, and what of it they spent in our other calls. Near 100 %, recording
//!   itself is what the frame waits for; far below, the threads were kept off
//!   the processors or slept.
//! - `title:wait_obj`, `title:wait_multi`, `title:wait_addr`, `title:sleep`: a
//!   wait of its own that took [`LONG`] or more ([`waited`]; victory-hle's
//!   `waits` stands in for the system's calls while a timeline is asked for).
//!   A call of ours that is waited for in this way keeps the time: the
//!   `Sleep(1)` between two looks at a DirectStorage status, or the event of a
//!   fence. `asleep on` says what the waits were for: the kind of object, its
//!   handle, and where in the title the call was made.
//! - `title:none`: none of these: its own code, a lock or a wait of its own
//!   that is shorter or does not pass through us, or no processor. The share of the time between its
//!   pushes that the thread was on a processor (by its cycle count) tells these
//!   apart.
//!
//! Calls that follow one another closely on a thread are one span
//! ([`JOIN`]): a burst has thousands of remaps and faults a frame. Outside the
//! window a site costs one relaxed load ([`super::stamping`]).

use std::cell::{Cell, OnceCell};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use super::sub::{Sub, SubSpan};
use super::sweep::Sweep;
use super::{Item, stamping};

/// A span's kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
#[repr(usize)]
pub enum Title {
    FenceWait,
    EventWait,
    PipeWait,
    CoWait,
    SyncHeaps,
    XmemRemap,
    Fault,
    DstorageWait,
    Submit,
    Present,
    Record,
    WaitObj,
    WaitMulti,
    WaitAddr,
    Sleep,
}

const KINDS: [Title; 15] = [
    Title::FenceWait,
    Title::EventWait,
    Title::PipeWait,
    Title::CoWait,
    Title::SyncHeaps,
    Title::XmemRemap,
    Title::Fault,
    Title::DstorageWait,
    Title::Submit,
    Title::Present,
    Title::Record,
    Title::WaitObj,
    Title::WaitMulti,
    Title::WaitAddr,
    Title::Sleep,
];
const N: usize = KINDS.len();

impl Title {
    fn name(self) -> &'static str {
        match self {
            Title::FenceWait => "title:fence_wait",
            Title::EventWait => "title:event_wait",
            Title::PipeWait => "title:pipe_wait",
            Title::CoWait => "title:co_wait",
            Title::SyncHeaps => "title:sync_heaps",
            Title::XmemRemap => "title:xmem_remap",
            Title::Fault => "title:fault_burst",
            Title::DstorageWait => "title:dstorage_wait",
            Title::Submit => "title:submit",
            Title::Present => "title:present",
            Title::Record => "title:record",
            Title::WaitObj => "title:wait_obj",
            Title::WaitMulti => "title:wait_multi",
            Title::WaitAddr => "title:wait_addr",
            Title::Sleep => "title:sleep",
        }
    }

    /// A wait of the title's own ([`waited`]).
    fn is_wait(self) -> bool {
        self >= Title::WaitObj
    }

    /// The longest pause between two calls of one span. The title polls a
    /// status once a `Sleep(1)`, which may take a timer's tick.
    fn join(self) -> Duration {
        match self {
            Title::DstorageWait => Duration::from_millis(20),
            _ => JOIN,
        }
    }
}

/// See the module docs.
const JOIN: Duration = Duration::from_micros(50);
/// Spans shorter than this are in the totals only.
const SHORT: Duration = Duration::from_micros(20);
/// The title's own waits are noted from here on ([`waited`]).
pub const LONG: Duration = Duration::from_micros(200);
/// Spans, and pushes, that a thread keeps.
const MOST: usize = 1 << 17;

/// What a wait of the title's own was for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct On {
    /// The kind of object (`event`, `semaphore`, ...), or of call.
    pub what: &'static str,
    /// Its handle or address; for a sleep the milliseconds.
    pub id: u64,
    /// Where the call was made: the callers' offsets in the title's image,
    /// innermost first (0: none).
    pub by: [u32; 3],
}

impl std::fmt::Display for On {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{:#x}", self.what, self.id)?;
        for (k, at) in self.by.iter().filter(|b| **b != 0).enumerate() {
            write!(f, "{}+{at:#x}", ["@", "<"][k.min(1)])?;
        }
        Ok(())
    }
}

/// One or more calls of a kind.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Burst<T> {
    pub(crate) kind: Title,
    pub(crate) from: T,
    pub(crate) to: T,
    pub(crate) calls: u32,
    /// The thread's cycles over the calls ([`Title::Record`]; else 0).
    pub(crate) ran: u64,
    /// What a wait of the title's own was for.
    pub(crate) on: Option<On>,
}

impl Burst<u64> {
    /// The share of a list's time in which its thread had a processor.
    /// `per_tick`: cycles.
    fn share(&self, per_tick: f64) -> f64 {
        self.ran as f64 / ((self.to - self.from) as f64 * per_tick)
    }
}

/// A thread's part of the window.
#[derive(Clone, Debug)]
pub(crate) struct Thread<T> {
    tid: u32,
    spans: Vec<Burst<T>>,
    /// When it pushed a job for the submit thread, and its cycle count then.
    pushes: Vec<(T, u64)>,
    /// Per kind: ns inside the calls themselves, and how many.
    totals: [(u64, u64); N],
    /// The cycles that the thread had in [`Title::Record`].
    recorded: u64,
}

struct Open {
    t: Thread<Instant>,
    /// The span of each kind that the next call may go on.
    open: [Option<Burst<Instant>>; N],
}

impl Open {
    fn note(&mut self, kind: Title, from: Instant, to: Instant, ran: u64) {
        self.note_on(kind, from, to, ran, None);
    }

    fn note_on(&mut self, kind: Title, from: Instant, to: Instant, ran: u64, on: Option<On>) {
        self.t.recorded += ran;
        let total = &mut self.t.totals[kind as usize];
        total.0 += to.saturating_duration_since(from).as_nanos() as u64;
        total.1 += 1;
        if let Some(b) = &mut self.open[kind as usize]
            && b.on == on
            && from.saturating_duration_since(b.to) <= kind.join()
        {
            b.to = b.to.max(to);
            b.calls += 1;
            b.ran += ran;
            return;
        }
        self.end(kind);
        self.open[kind as usize] = Some(Burst {
            kind,
            from,
            to,
            calls: 1,
            ran,
            on,
        });
    }

    fn end(&mut self, kind: Title) {
        if let Some(b) = self.open[kind as usize].take()
            && b.to.saturating_duration_since(b.from) >= SHORT
            && self.t.spans.len() < MOST
        {
            self.t.spans.push(b);
        }
    }

    fn take(&mut self) -> Thread<Instant> {
        KINDS.into_iter().for_each(|k| self.end(k));
        let empty = Thread {
            tid: self.t.tid,
            spans: Vec::new(),
            pushes: Vec::new(),
            totals: [(0, 0); N],
            recorded: 0,
        };
        std::mem::replace(&mut self.t, empty)
    }
}

type Shared = Arc<Mutex<Open>>;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Every thread that has noted something.
static THREADS: Mutex<Vec<Shared>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: OnceCell<Shared> = const { OnceCell::new() };
    /// Since when this thread records a list ([`recording`]), and its cycle
    /// count then.
    static RECORDING: Cell<Option<(Instant, u64)>> = const { Cell::new(None) };
}

/// `f` with the calling thread's part, unless it is the submit thread or ends.
fn with_mine(f: impl FnOnce(&Shared)) {
    if crate::pipe::on_a_worker() {
        return;
    }
    let _ = MINE.try_with(|m| {
        f(m.get_or_init(|| {
            let mine = Arc::new(Mutex::new(Open {
                t: Thread {
                    tid: crate::lockrank::os_tid(),
                    spans: Vec::new(),
                    pushes: Vec::new(),
                    totals: [(0, 0); N],
                    recorded: 0,
                },
                open: [None; N],
            }));
            lock(&THREADS).push(mine.clone());
            mine
        }))
    });
}

/// A call of the title under way, noted when dropped.
#[must_use = "the span ends when this is dropped"]
pub struct Span(Option<(Title, Instant)>);

/// Begins a span of the calling thread, if the window is open.
#[inline]
pub fn span(kind: Title) -> Span {
    Span(stamping().then(|| (kind, Instant::now())))
}

impl Drop for Span {
    #[inline]
    fn drop(&mut self) {
        if let Some((kind, from)) = self.0 {
            note(kind, from, 0);
        }
    }
}

/// The calling thread was in a call of `kind` from `from` until now, and had
/// `ran` cycles in it (0: not asked).
#[cold]
fn note(kind: Title, from: Instant, ran: u64) {
    let to = Instant::now();
    with_mine(|m| lock(m).note(kind, from, to, ran));
}

/// Whether a timeline is asked for: only then is it worth standing in for the
/// system's waits ([`waited`]).
pub fn wanted() -> bool {
    super::wanted()
}

/// Whether the window is open (one relaxed load).
#[inline]
pub fn open() -> bool {
    stamping()
}

/// The calling thread was in a wait of the title's own from `from` until now,
/// for what `on` says. Only one of [`LONG`] or more is noted, and only for it
/// is `on` asked.
#[inline]
pub fn waited(kind: Title, from: Instant, on: impl FnOnce() -> On) {
    let to = Instant::now();
    if to.saturating_duration_since(from) >= LONG {
        let on = on();
        with_mine(|m| lock(m).note_on(kind, from, to, 0, Some(on)));
    }
}

/// The calling thread looked at something it waits for, and it was not there.
#[inline]
pub fn poll(kind: Title) {
    if stamping() {
        note(kind, Instant::now(), 0);
    }
}

/// The calling thread begins (`Reset`) or ends (`Close`) a list. The title
/// records one at a time on a thread; a list closed by another is not timed.
#[inline]
pub fn recording(begins: bool) {
    if stamping() {
        let now = (Instant::now(), cycles::mine());
        let from = RECORDING.with(|r| r.replace(begins.then_some(now)));
        if !begins && let Some((from, before)) = from {
            note(Title::Record, from, now.1.saturating_sub(before));
        }
    }
}

/// The calling thread pushed a job at `at` ([`crate::pipe`]).
#[inline]
pub(crate) fn pushed(at: Instant) {
    if stamping() {
        with_mine(|m| {
            let mut m = lock(m);
            if m.t.pushes.len() < MOST {
                m.t.pushes.push((at, cycles::mine()));
            }
        });
    }
}

/// A thread's wait for an event that we set ([`Title::EventWait`]).
pub(crate) struct Asked(Shared, Instant);

/// The calling thread asks for an event, if the window is open.
pub(crate) fn ask() -> Option<Asked> {
    let mut asked = None;
    if stamping() {
        with_mine(|m| asked = Some(Asked(m.clone(), Instant::now())));
    }
    asked
}

impl Asked {
    /// The event is being set.
    pub(crate) fn met(self) {
        lock(&self.0).note(Title::EventWait, self.1, Instant::now(), 0);
    }
}

/// What the window collected.
pub(crate) fn take() -> Vec<Thread<Instant>> {
    let threads: Vec<Shared> = lock(&THREADS).clone();
    let mut out: Vec<Thread<Instant>> = threads.iter().map(|t| lock(t).take()).collect();
    out.retain(|t| !t.pushes.is_empty() || t.totals.iter().any(|t| t.1 > 0));
    out
}

impl Thread<Instant> {
    pub(crate) fn in_ticks(self, ticks: &dyn Fn(Instant) -> u64) -> Thread<u64> {
        let at = |b: Burst<Instant>| Burst {
            kind: b.kind,
            from: ticks(b.from),
            to: ticks(b.to),
            calls: b.calls,
            ran: b.ran,
            on: b.on,
        };
        Thread {
            tid: self.tid,
            spans: self.spans.into_iter().map(at).collect(),
            pushes: self.pushes.iter().map(|&(t, c)| (ticks(t), c)).collect(),
            totals: self.totals,
            recorded: self.recorded,
        }
    }
}

/// `spans` for [`Sweep`].
fn sweep<'a>(spans: impl Iterator<Item = &'a Burst<u64>>) -> Sweep<'a, Burst<u64>> {
    Sweep::new(spans, |s| (s.from, s.to))
}

/// Ticks in each kind of call: first in none, then by [`Title`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Spent([u64; N + 1]);

impl Spent {
    fn add(&mut self, kind: Option<Title>, ticks: u64) {
        self.0[kind.map_or(0, |k| k as usize + 1)] += ticks;
    }

    fn sum(&mut self, other: &Spent) {
        self.0.iter_mut().zip(other.0).for_each(|(a, b)| *a += b);
    }

    /// The kinds it has any of.
    fn some(&self) -> impl Iterator<Item = (Option<Title>, u64)> + '_ {
        let kinds = std::iter::once(None).chain(KINDS.map(Some));
        kinds.zip(self.0).filter(|e| e.1 > 0)
    }
}

/// How long the thread was in each kind of call over `[a, b)`, in ticks: each
/// moment to the call begun last (a fault inside a mapping call is the
/// fault's), and to a wait of the title's own only where it was in no call of
/// ours, or in the recording of a list. `None`: in none. `within`: its spans that reach in, by start.
/// `cuts`: scratch.
fn over(within: &[&Burst<u64>], a: u64, b: u64, out: &mut Spent, cuts: &mut Vec<u64>) {
    if let [] | [_] = within {
        let one = within.first().map_or(0, |s| {
            let ticks = s.to.min(b).saturating_sub(s.from.max(a));
            out.add(Some(s.kind), ticks);
            ticks
        });
        out.add(None, b - a - one);
        return;
    }
    cuts.clear();
    cuts.extend(within.iter().flat_map(|s| [s.from.max(a), s.to.min(b)]));
    cuts.extend([a, b]);
    cuts.sort_unstable();
    cuts.dedup();
    for w in cuts.windows(2) {
        let mut there = within
            .iter()
            .rev()
            .filter(|s| s.from <= w[0] && s.to >= w[1]);
        let ours = |s: &&&Burst<u64>| !s.kind.is_wait() && s.kind != Title::Record;
        let top = there.clone().find(ours);
        let top = top.or_else(|| there.clone().find(|s| s.kind.is_wait()));
        out.add(top.or_else(|| there.next()).map(|s| s.kind), w[1] - w[0]);
    }
}

/// A stretch in which the card was dry and no job was pushed.
#[derive(Debug, PartialEq)]
pub(crate) struct Gap {
    from: u64,
    to: u64,
    /// The thread that pushed the next job, by its place in the list.
    by: Option<usize>,
    /// What it did meanwhile.
    did: Spent,
    /// Every other thread's time in each kind of call, added up.
    others: Spent,
    /// The pusher's cycles since its push before, and the ticks since then.
    ran: Option<(u64, u64)>,
    /// What waits of its own it was in, and for how many ticks.
    asleep: Vec<(On, u64)>,
}

/// The [`Gap`]s. `items`: by start; `subs`: [`super::sub::flat`]'s.
pub(crate) fn gaps(items: &[Item], subs: &[SubSpan<u64>], threads: &[Thread<u64>]) -> Vec<Gap> {
    // Every push, in order: when, whose, and its place among that thread's.
    let mut pushes: Vec<(u64, usize, usize)> = threads
        .iter()
        .enumerate()
        .flat_map(|(t, th)| (th.pushes.iter().enumerate()).map(move |(k, p)| (p.0, t, k)))
        .collect();
    pushes.sort_unstable();
    let idle: Vec<&SubSpan<u64>> = (subs.iter())
        .filter(|s| s.state == Sub::IdleWaitTitle)
        .collect();
    let mut calls: Vec<_> = threads.iter().map(|t| sweep(t.spans.iter())).collect();
    let (mut out, mut cuts) = (Vec::new(), Vec::new());
    // The first idle span not over yet, and the first push after the last one.
    let (mut first, mut next) = (0, 0);
    let mut busy_to = items.first().map_or(0, |i| i.start);
    for it in items {
        while idle.get(first).is_some_and(|s| s.to <= busy_to) {
            first += 1;
        }
        for s in idle[first..].iter().take_while(|s| s.from < it.start) {
            let (a, b) = (s.from.max(busy_to), s.to.min(it.start));
            if a >= b {
                continue;
            }
            // The idle time ends with the push.
            while pushes.get(next).is_some_and(|p| p.0 < s.to) {
                next += 1;
            }
            let push = pushes.get(next);
            let by = push.map(|p| p.1);
            let (mut did, mut others) = (Spent::default(), Spent::default());
            let mut asleep = Vec::new();
            for (t, calls) in calls.iter_mut().enumerate() {
                let into = if Some(t) == by { &mut did } else { &mut others };
                let within = calls.over(a, b);
                over(within, a, b, into, &mut cuts);
                if Some(t) == by {
                    let clip = |s: &&Burst<u64>| s.to.min(b).saturating_sub(s.from.max(a));
                    asleep.extend(within.iter().filter_map(|s| Some((s.on?, clip(s)))));
                }
            }
            // (Only their calls.)
            others.0[0] = 0;
            out.push(Gap {
                from: a,
                to: b,
                by,
                did,
                others,
                ran: push.filter(|p| p.2 > 0).map(|&(_, t, k)| {
                    let p = &threads[t].pushes[k - 1..=k];
                    (p[1].1.saturating_sub(p[0].1), p[1].0 - p[0].0)
                }),
                asleep,
            });
        }
        busy_to = busy_to.max(it.end);
    }
    out
}

/// The ticks and gaps of each thing that was waited for in `gaps`, longest
/// first.
fn asleep<'a>(gaps: impl Iterator<Item = &'a Gap>) -> Vec<(On, u64, u32)> {
    let mut all = std::collections::BTreeMap::<On, (u64, u32)>::new();
    for (on, ticks) in gaps.flat_map(|g| &g.asleep) {
        let e = all.entry(*on).or_default();
        *e = (e.0 + ticks, e.1 + 1);
    }
    let mut all: Vec<_> = all.into_iter().map(|(on, (t, n))| (on, t, n)).collect();
    all.sort_by_key(|e| std::cmp::Reverse(e.1));
    all
}

/// The recording threads' time between `Reset` and `Close`.
#[derive(Debug, Default, PartialEq)]
struct Recorded {
    /// Ticks, and cycles that the threads had in them.
    wall: u64,
    ran: u64,
    /// By the share of its time that a list's thread had a processor (a quarter
    /// each): lists, and their ticks.
    by_share: [(u32, u64); 4],
    /// What the threads were in meanwhile (`None`: the recording itself, or
    /// code of the title's).
    within: Spent,
}

/// [`Recorded`] over the part of `[a, b)` that lists were open in; a list's
/// cycles are spread evenly over its time. `per_tick`: cycles.
fn recorded(threads: &[Thread<u64>], a: u64, b: u64, per_tick: f64) -> Recorded {
    let (mut out, mut cuts) = (Recorded::default(), Vec::new());
    for th in threads {
        // (Only the calls inside a list; the list itself is not one. A thread's
        // lists come one after another.)
        let mut calls = sweep((th.spans.iter()).filter(|s| s.kind != Title::Record));
        for l in th.spans.iter().filter(|s| s.kind == Title::Record) {
            let (from, to) = (l.from.max(a), l.to.min(b));
            if from >= to {
                continue;
            }
            let share = l.share(per_tick);
            let ticks = to - from;
            out.wall += ticks;
            out.ran += (ticks as f64 * share * per_tick) as u64;
            let by = &mut out.by_share[((share * 4.0) as usize).min(3)];
            by.0 += l.calls;
            by.1 += ticks;
            over(calls.over(from, to), from, to, &mut out.within, &mut cuts);
        }
    }
    out
}

/// [`recorded`]'s `wall` and `ran`, added up over `gaps`, which are in order.
fn recorded_in(threads: &[Thread<u64>], gaps: &[Gap], per_tick: f64) -> (u64, u64) {
    let (mut wall, mut ran) = (0, 0);
    for th in threads {
        let mut lists = sweep(th.spans.iter().filter(|s| s.kind == Title::Record));
        for g in gaps {
            for l in lists.over(g.from, g.to) {
                let ticks = l.to.min(g.to).saturating_sub(l.from.max(g.from));
                if ticks > 0 {
                    wall += ticks;
                    ran += (ticks as f64 * l.share(per_tick) * per_tick) as u64;
                }
            }
        }
    }
    (wall, ran)
}

/// The window's log lines. `t0`: the timeline's 0; `each`: also the spans one by
/// one, those of the threads that push jobs.
pub(crate) fn report(
    items: &[Item],
    subs: &[SubSpan<u64>],
    threads: &[Thread<u64>],
    t0: u64,
    period_ns: f64,
    each: bool,
) {
    if threads.is_empty() {
        return;
    }
    let ms = |t: u64| t as f64 * period_ns / 1e6;
    let at = |t: u64| (t as f64 - t0 as f64) * period_ns / 1e6;
    let text = |m: &Spent| {
        let mut v: Vec<_> = m.some().filter(|e| ms(e.1) >= 0.05).collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1));
        v.iter()
            .map(|(k, t)| format!("{}={:.1}", k.map_or("title:none", Title::name), ms(*t)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    if each {
        for th in threads.iter().filter(|t| !t.pushes.is_empty()) {
            for s in &th.spans {
                tracing::info!(
                    "vk card timeline: {:9.2} {:7.2} {} tid={} calls={}{}",
                    at(s.from),
                    ms(s.to.saturating_sub(s.from)),
                    s.kind.name(),
                    th.tid,
                    s.calls,
                    s.on.map_or(String::new(), |on| format!(" on={on}"))
                );
            }
        }
    }
    let gaps = gaps(items, subs, threads);
    // What the waits were for: `<on>=<ms>/<gaps>`.
    let slept = |of: Vec<(On, u64, u32)>| {
        let of = of.into_iter().take(8).filter(|e| ms(e.1) >= 0.05);
        let v: Vec<_> = of
            .map(|(on, t, n)| format!("{on}={:.1}/{n}", ms(t)))
            .collect();
        if v.is_empty() {
            return String::new();
        }
        format!("; asleep on: {}", v.join(" "))
    };
    let sum = |of: &dyn Fn(&Gap) -> &Spent, keep: &dyn Fn(&Gap) -> bool| {
        let mut all = Spent::default();
        gaps.iter().filter(|g| keep(g)).for_each(|g| all.sum(of(g)));
        all
    };
    let len = |keep: &dyn Fn(&Gap) -> bool| {
        ms(gaps.iter().filter(|g| keep(g)).map(|g| g.to - g.from).sum())
    };
    let rate = cycles::per_ns();
    // Of the time between two pushes, how much the thread had a processor.
    let on_cpu = |ran: (u64, u64)| match rate {
        Some(r) if ran.1 > 0 => {
            let pct = ran.0 as f64 / r / (ran.1 as f64 * period_ns) * 100.0;
            format!("on a processor {pct:.0}% of {:.1} ms", ms(ran.1))
        }
        _ => "on a processor ?".into(),
    };
    tracing::info!(
        "vk card gap attribution: the card dry and no job pushed: {} times, {:.1} ms; the thread that pushed next: {}; the other threads, added up: {}",
        gaps.len(),
        len(&|_| true),
        text(&sum(&|g| &g.did, &|_| true)),
        text(&sum(&|g| &g.others, &|_| true)),
    );
    let mut by: Vec<Option<usize>> = gaps.iter().map(|g| g.by).collect();
    by.sort_unstable();
    by.dedup();
    for t in by {
        let mine = |g: &Gap| g.by == t;
        let ran = (gaps.iter().filter(|g| mine(g)))
            .filter_map(|g| g.ran)
            .fold((0, 0), |a, r| (a.0 + r.0, a.1 + r.1));
        tracing::info!(
            "vk card gap attribution:   pushed next by tid {}: {:.1} ms: {}; between its pushes {}{}",
            t.map_or("?".into(), |t| threads[t].tid.to_string()),
            len(&mine),
            text(&sum(&|g| &g.did, &mine)),
            on_cpu(ran),
            slept(asleep(gaps.iter().filter(|g| mine(g))))
        );
    }
    let mut longest: Vec<&Gap> = gaps.iter().collect();
    longest.sort_by_key(|g| std::cmp::Reverse(g.to - g.from));
    let per_tick = rate.map(|r| r * period_ns);
    // The lists that other threads had open meanwhile: how many at a time.
    let open = |g: &Gap| match per_tick.map(|p| recorded(threads, g.from, g.to, p)) {
        Some(r) if r.wall > 0 => format!(
            "; {:.1} lists open, their threads {}",
            r.wall as f64 / (g.to - g.from) as f64,
            on_cpu((r.ran, r.wall))
        ),
        _ => String::new(),
    };
    for g in longest.iter().take(12) {
        tracing::info!(
            "vk card gap attribution:   {:9.2} {:7.2} no job, tid {}: {}; between its pushes {}; others: {}{}{}",
            at(g.from),
            ms(g.to - g.from),
            g.by.map_or("?".into(), |t| threads[t].tid.to_string()),
            text(&g.did),
            g.ran.map_or("?".into(), on_cpu),
            text(&g.others),
            open(g),
            slept(asleep(std::iter::once(*g)))
        );
    }
    if let Some(per_tick) = per_tick {
        let all = recorded(threads, 0, u64::MAX, per_tick);
        let (dry_wall, dry_ran) = recorded_in(threads, &gaps, per_tick);
        // (The short lists too, which have no span.)
        let (ns, lists, ran) = threads.iter().fold((0, 0, 0), |a, t| {
            let r = t.totals[Title::Record as usize];
            (a.0 + r.0, a.1 + r.1, a.2 + t.recorded)
        });
        let by: Vec<String> = (["<25%", "<50%", "<75%", "75%+"].iter())
            .zip(&all.by_share)
            .map(|(name, (n, t))| format!("{name}={:.1}/{n}", ms(*t)))
            .collect();
        tracing::info!(
            "vk card gap attribution: title:record: {lists} lists, {}; while the card was dry and no job was pushed {}; by a list's share (ms/lists): {}; in them: {}",
            on_cpu((ran, (ns as f64 / period_ns) as u64)),
            on_cpu((dry_ran, dry_wall)),
            by.join(" "),
            text(&all.within)
        );
    }
    let totals: Vec<String> = KINDS
        .iter()
        .map(|&k| {
            let (ns, n) = threads.iter().fold((0, 0), |a, t| {
                let t = t.totals[k as usize];
                (a.0 + t.0, a.1 + t.1)
            });
            format!("{}={:.1}/{n}", k.name(), ns as f64 / 1e6)
        })
        .collect();
    tracing::info!(
        "vk card gap attribution: the title's calls in the window, {} threads (ms/calls): {}",
        threads.len(),
        totals.join(" ")
    );
}

/// How long a thread has had a processor, by its cycle count.
mod cycles {
    /// The calling thread's cycles so far (0 where there is no such count).
    #[cfg(windows)]
    pub(super) fn mine() -> u64 {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn QueryThreadCycleTime(thread: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
        }
        let mut c = 0u64;
        // SAFETY: the calling thread's pseudo-handle; `c` is written.
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
        c
    }

    #[cfg(not(windows))]
    pub(super) fn mine() -> u64 {
        0
    }

    /// Cycles a nanosecond, measured over 10 ms (the dump's thread).
    #[cfg(all(windows, target_arch = "x86_64"))]
    pub(super) fn per_ns() -> Option<f64> {
        // SAFETY: every x86-64 processor has the instruction.
        let now = || unsafe { core::arch::x86_64::_rdtsc() };
        let (t, c) = (std::time::Instant::now(), now());
        std::thread::sleep(std::time::Duration::from_millis(10));
        let c = now().saturating_sub(c);
        Some(c as f64 / t.elapsed().as_nanos() as f64).filter(|r| *r > 0.0)
    }

    #[cfg(not(all(windows, target_arch = "x86_64")))]
    pub(super) fn per_ns() -> Option<f64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn burst(kind: Title, from: u64, to: u64) -> Burst<u64> {
        Burst {
            kind,
            from,
            to,
            calls: 1,
            ran: 0,
            on: None,
        }
    }

    fn spent<const K: usize>(of: [(Option<Title>, u64); K]) -> Spent {
        let mut s = Spent::default();
        of.into_iter().for_each(|(k, n)| s.add(k, n));
        s
    }

    fn thread(tid: u32, spans: Vec<Burst<u64>>, pushes: Vec<(u64, u64)>) -> Thread<u64> {
        Thread {
            tid,
            spans,
            pushes,
            totals: [(0, 0); N],
            recorded: 0,
        }
    }

    fn item(start: u64, end: u64) -> Item {
        Item {
            start,
            end,
            kind: None,
            q: Some(0),
            ahead: Some(0),
            sub: None,
            name: String::new(),
            detail: String::new(),
            calls: 0,
            waits: Vec::new(),
            signal: None,
        }
    }

    fn idle(from: u64, to: u64) -> SubSpan<u64> {
        SubSpan {
            state: Sub::IdleWaitTitle,
            what: "",
            what_ns: 0,
            from,
            to,
        }
    }

    /// Calls in a row are one span, others are not, and short ones count in the
    /// totals only.
    #[test]
    fn vk_cpu_p99_calls_in_a_row_are_one_span() {
        let t0 = Instant::now();
        let us = |n| t0 + Duration::from_micros(n);
        let mut o = Open {
            t: thread_at(7),
            open: [None; N],
        };
        for k in 0..100 {
            o.note(Title::XmemRemap, us(k * 12), us(k * 12 + 11), 0);
            o.note(Title::Fault, us(k * 1000), us(k * 1000 + 5), 0);
        }
        o.note(Title::XmemRemap, us(5000), us(5100), 0);
        // The title's poll, once a millisecond or two.
        for k in 0..10 {
            o.note(Title::DstorageWait, us(k * 2000), us(k * 2000), 0);
        }
        let t = o.take();
        let of = |k| (t.spans.iter()).filter(move |s| s.kind == k);
        let remaps: Vec<_> = of(Title::XmemRemap).collect();
        assert_eq!(remaps.len(), 2);
        assert_eq!((remaps[0].from, remaps[0].to), (us(0), us(99 * 12 + 11)));
        assert_eq!((remaps[0].calls, remaps[1].calls), (100, 1));
        assert_eq!(of(Title::Fault).count(), 0);
        assert_eq!(t.totals[Title::Fault as usize], (500_000, 100));
        assert_eq!(of(Title::DstorageWait).next().unwrap().to, us(18_000));
        assert!(o.take().spans.is_empty(), "taken");
    }

    fn thread_at(tid: u32) -> Thread<Instant> {
        Thread {
            tid,
            spans: Vec::new(),
            pushes: Vec::new(),
            totals: [(0, 0); N],
            recorded: 0,
        }
    }

    /// A gap is the pushing thread's: what it did, innermost first, and nothing
    /// that lies outside; the other threads' calls stand apart.
    #[test]
    fn vk_cpu_p99_a_title_gap_is_told_by_the_thread_that_pushed_next() {
        use Title::*;
        let threads = [
            thread(
                1,
                vec![
                    burst(XmemRemap, 90, 150),
                    burst(Fault, 120, 130),
                    burst(FenceWait, 160, 180),
                    burst(FenceWait, 500, 600),
                ],
                vec![(50, 1000), (200, 1090), (700, 1100)],
            ),
            thread(2, vec![burst(Fault, 100, 200)], vec![(400, 5)]),
        ];
        // The card ran out at 100; the submit thread was idle from 60 on.
        let items = [item(0, 100), item(250, 300), item(450, 800)];
        let subs = [idle(60, 200), idle(310, 400), idle(500, 700)];
        let got = gaps(&items, &subs, &threads);
        assert_eq!(got.len(), 2, "no gap while the card has work: {got:?}");
        let g = &got[0];
        assert_eq!((g.from, g.to, g.by), (100, 200, Some(0)));
        let did = [
            (None, 10 + 20),
            (Some(FenceWait), 20),
            (Some(XmemRemap), 40),
            (Some(Fault), 10),
        ];
        assert_eq!(g.did, spent(did));
        assert_eq!(g.others, spent([(Some(Fault), 100)]));
        assert_eq!(g.ran, Some((90, 150)));
        let g = &got[1];
        assert_eq!((g.from, g.to, g.by), (310, 400, Some(1)));
        assert_eq!(g.did, spent([(None, 90)]));
        assert_eq!(g.ran, None, "its first push");
        report(&items, &subs, &threads, 0, 1e6, true);
    }

    /// A wait of the title's own has its time where none of our calls has it,
    /// also inside the recording of a list, and is told by what it was for.
    #[test]
    fn vk_cpu_p99_a_gap_says_what_the_title_slept_on() {
        use Title::*;
        let on = |id| On {
            what: "semaphore",
            id,
            by: [0x1784d5, 0x5c3a0, 0],
        };
        let wait = |kind, from, to, id| Burst {
            on: Some(on(id)),
            ..burst(kind, from, to)
        };
        let threads = [thread(
            1,
            vec![
                burst(Record, 90, 130),
                wait(WaitObj, 95, 120, 7),
                burst(DstorageWait, 140, 170),
                wait(Sleep, 145, 160, 1),
                wait(WaitObj, 180, 195, 7),
            ],
            vec![(50, 1000), (200, 1090)],
        )];
        let items = [item(0, 100), item(250, 300)];
        let subs = [idle(60, 200)];
        let got = gaps(&items, &subs, &threads);
        let did = [
            (Some(WaitObj), 20 + 15),
            (Some(Record), 10),
            (Some(DstorageWait), 30),
            (None, 10 + 10 + 5),
        ];
        assert_eq!(got[0].did, spent(did));
        assert_eq!(
            asleep(got.iter()),
            [(on(7), 20 + 15, 2), (on(1), 15, 1)],
            "by what it is, longest first"
        );
        assert_eq!(on(7).to_string(), "semaphore:0x7@+0x1784d5<+0x5c3a0");
        report(&items, &subs, &threads, 0, 1e6, true);
    }

    /// Waits for one thing in a row are one span, for two things two.
    #[test]
    fn vk_cpu_p99_waits_for_different_things_stay_apart() {
        let t0 = Instant::now();
        let us = |n| t0 + Duration::from_micros(n);
        let mut o = Open {
            t: thread_at(7),
            open: [None; N],
        };
        let on = |id| {
            Some(On {
                id,
                ..On::default()
            })
        };
        for (k, id) in [(0, 1), (1, 1), (2, 2), (3, 1)] {
            o.note_on(Title::WaitObj, us(k * 310), us(k * 310 + 300), 0, on(id));
        }
        let t = o.take();
        let got: Vec<_> = t
            .spans
            .iter()
            .map(|s| (s.on.unwrap().id, s.calls))
            .collect();
        assert_eq!(got, [(1, 2), (2, 1), (1, 1)]);
    }

    /// A list's thread had a processor for its cycles' share of the list, also
    /// of the part of it that a gap covers; our other calls in it stand apart.
    #[test]
    fn vk_cpu_p99_a_list_says_how_long_its_thread_had_a_processor() {
        use Title::*;
        // Two cycles a tick.
        let list = |from, to, ran| Burst {
            ran,
            ..burst(Record, from, to)
        };
        let threads = [
            // Starved (a tenth), then flat out.
            thread(1, vec![list(0, 100, 20), list(200, 300, 200)], vec![]),
            thread(2, vec![list(50, 150, 100), burst(Fault, 60, 90)], vec![]),
        ];
        let r = recorded(&threads, 0, u64::MAX, 2.0);
        assert_eq!((r.wall, r.ran), (300, 320));
        assert_eq!(r.by_share, [(1, 100), (0, 0), (1, 100), (1, 100)]);
        assert_eq!(r.within, spent([(None, 270), (Some(Fault), 30)]));
        // The gap 80..120: 20 of the first list, 40 of the third.
        let r = recorded(&threads, 80, 120, 2.0);
        assert_eq!((r.wall, r.ran), (60, 4 + 40));
        assert_eq!(r.within, spent([(None, 50), (Some(Fault), 10)]));
        assert_eq!(recorded(&threads, 150, 200, 2.0), Recorded::default());
    }

    /// Run 2900's size: 70,000 gaps and 140,000 spans, on eight threads
    /// that are in a call half of the time. The
    /// lines came after 6.5 s of looking at every span for every gap.
    /// (Here some 46 ms, a release build; the bound leaves room for a busy PC.)
    #[test]
    fn serial_vk_cpu_p99_the_gaps_of_a_busy_window_are_told_at_once() {
        use Title::*;
        const GAPS: u64 = 70_000;
        const THREADS: u64 = 8;
        let items: Vec<Item> = (0..=GAPS).map(|k| item(k * 100, k * 100 + 60)).collect();
        let subs: Vec<_> = (0..GAPS)
            .map(|k| idle(k * 100 + 60, k * 100 + 99))
            .collect();
        let per = 140_000 / THREADS;
        let step = GAPS * 100 / per;
        let threads: Vec<_> = (0..THREADS)
            .map(|t| {
                let spans = (0..per).map(|k| {
                    let kind = if k % 2 == 0 { Record } else { Fault };
                    let from = k * step + t * 7;
                    Burst {
                        ran: 100,
                        ..burst(kind, from, from + step / 2)
                    }
                });
                let pushes = (0..GAPS).filter(|k| k % THREADS == t);
                let pushes = pushes.map(|k| (k * 100 + 99, k)).collect();
                thread(t as u32, spans.collect(), pushes)
            })
            .collect();
        let t = Instant::now();
        let got = gaps(&items, &subs, &threads);
        let (wall, ran) = recorded_in(&threads, &got, 2.0);
        let all = recorded(&threads, 0, u64::MAX, 2.0);
        let took = t.elapsed();
        println!("bench timeline: {} gaps in {took:?}", got.len());
        assert_eq!(got.len(), GAPS as usize);
        assert!(all.wall > wall && ran > 0);
        // The same as a look at every span, for some of them.
        for g in got.iter().step_by(9_973) {
            let one = recorded(&threads, g.from, g.to, 2.0);
            assert_eq!(
                recorded_in(&threads, std::slice::from_ref(g), 2.0),
                (one.wall, one.ran)
            );
        }
        let most = if cfg!(debug_assertions) { 1500 } else { 250 };
        assert!(took < Duration::from_millis(most), "{took:?}");
    }

    /// Nothing is kept outside the window, and what threads note inside it, the
    /// submit thread's own calls apart, comes out once.
    #[test]
    fn vk_gpu_p99_the_titles_calls_are_noted_in_the_window() {
        use crate::pipe::{JobKind, PipeQueue};
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let me = crate::lockrank::os_tid();
        let mine = |v: Vec<Thread<Instant>>| v.into_iter().find(|t| t.tid == me);
        let nap = || std::thread::sleep(Duration::from_millis(2));
        let q = PipeQueue::new("title-test", 4, || {}).unwrap();
        let used = || {
            let _s = span(Title::SyncHeaps);
            nap();
            // (A short one is not asked what it is for.)
            waited(Title::WaitObj, Instant::now(), || unreachable!());
            if open() {
                let t = Instant::now();
                nap();
                waited(Title::Sleep, t, || On {
                    id: 2,
                    ..On::default()
                });
            }
        };
        used();
        assert!(mine(take()).is_none(), "no window");
        super::super::test_open(&k.dev);
        used();
        recording(true);
        nap();
        recording(false);
        let asked = ask().unwrap();
        q.push(
            Box::new(move || {
                let _not_the_titles = span(Title::Fault);
                nap();
                asked.met();
                Ok(())
            }),
            JobKind::Flush,
        );
        q.drain();
        super::super::close();
        drop(q);
        let t = mine(super::super::take().expect("a clock").title).expect("this thread");
        super::super::shutdown(&k.dev.device);
        for kind in [
            Title::SyncHeaps,
            Title::Record,
            Title::EventWait,
            Title::Sleep,
        ] {
            let s: Vec<_> = t.spans.iter().filter(|s| s.kind == kind).collect();
            assert_eq!(s.len(), 1, "{kind:?}");
            assert!(s[0].to - s[0].from >= Duration::from_millis(2));
        }
        assert_eq!(t.totals[Title::Fault as usize], (0, 0));
        assert_eq!(t.totals[Title::PipeWait as usize].1, 1, "the drain");
        assert_eq!(t.pushes.len(), 1);
        k.vvl_check().unwrap();
    }
}
