//! What the submit thread (`vk-pipe-submit`, the worker of
//! [`crate::pipe::PipeQueue`]) did through the timeline's window.
//!
//! A gap before a late submission has two causes that the timeline could not
//! tell apart: the title had not handed the work over yet, or the submit
//! thread was still busy with earlier work. The spans here are of that one
//! thread, nested as its calls are; [`flat`] gives each moment to the innermost:
//!
//! - `sub:idle_wait_title`: no job; the title has pushed none.
//! - `sub:wake`: a job is pushed, and the thread has not taken it up yet.
//! - `sub:mem_before(<its longest part>)`, `sub:hook(..)` (the release hook,
//!   the early ring copy and its wait for the write-watch), `sub:qsub(..)`
//!   (`vkQueueSubmit2`, its queue lock, `vkQueueBindSparse`),
//!   `sub:present(..)` (the present job with its acquire, the present calls).
//! - `sub:wait`: a release's wait for a list still pending; `sub:hold`: a pump
//!   held for the next job; `sub:release(<its step>)`, `sub:job(..)`: the rest
//!   of each. The memory half's phases are spans inside `sub:mem_before`, by
//!   their names in the slow-frame line.
//!
//! Nothing is taken or kept outside the window: [`super::stamping`] is one
//! relaxed load.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::time::Instant;

use super::{Host, Item, Kind, stamping, state};

/// A span's state, outermost first where they nest.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub(crate) enum Sub {
    IdleWaitTitle,
    Wake,
    Job,
    Release,
    Hold,
    Wait,
    MemBefore,
    Hook,
    Present,
    Qsub,
}

impl Sub {
    fn name(self) -> &'static str {
        match self {
            Sub::IdleWaitTitle => "sub:idle_wait_title",
            Sub::Wake => "sub:wake",
            Sub::Job => "sub:job",
            Sub::Release => "sub:release",
            Sub::Hold => "sub:hold",
            Sub::Wait => "sub:wait",
            Sub::MemBefore => "sub:mem_before",
            Sub::Hook => "sub:hook",
            Sub::Present => "sub:present",
            Sub::Qsub => "sub:qsub",
        }
    }
}

/// A span, its ends of type `T` (host instants as noted, card ticks in the
/// dump).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SubSpan<T> {
    pub(crate) state: Sub,
    pub(crate) what: &'static str,
    /// What `what` alone took, ns (`mem_before`'s longest part).
    pub(crate) what_ns: u64,
    pub(crate) from: T,
    pub(crate) to: T,
}

impl<T> SubSpan<T> {
    pub(crate) fn label(&self) -> String {
        match (self.what, self.what_ns) {
            ("", _) => self.state.name().to_string(),
            (w, 0) => format!("{}({w})", self.state.name()),
            (w, ns) => format!("{}({w}:{:.2})", self.state.name(), ns as f64 / 1e6),
        }
    }
}

thread_local! {
    /// The longest part of the memory half under way, and its ns.
    static PART: Cell<(&'static str, u64)> = const { Cell::new(("", 0)) };
}

/// The memory half that ends now had `what` as its longest part.
pub(crate) fn mem_part(what: &'static str, ns: u64) {
    PART.with(|p| p.set((what, ns)));
}

/// Notes a span of the calling thread, if it is the submit thread and the
/// window is open.
pub(crate) fn note(sub: Sub, what: &'static str, from: Instant, to: Instant) {
    if stamping() && crate::pipe::on_a_worker() {
        push(sub, what, 0, from, to);
    }
}

/// The steps of a release one after another, each a `sub:release` span.
pub(crate) struct Laps(Option<Instant>);

impl Laps {
    pub(crate) fn new() -> Laps {
        Laps(stamping().then(Instant::now))
    }

    /// The step `what` ends, and the next begins.
    pub(crate) fn lap(&mut self, what: &'static str) {
        if let Some(from) = &mut self.0 {
            let now = Instant::now();
            note(Sub::Release, what, *from, now);
            *from = now;
        }
    }

    /// The time since the last step ended was something else's.
    pub(crate) fn skip(&mut self) {
        if let Some(from) = &mut self.0 {
            *from = Instant::now();
        }
    }
}

fn push(sub: Sub, what: &'static str, what_ns: u64, from: Instant, to: Instant) {
    state().subs.push(SubSpan {
        state: sub,
        what,
        what_ns,
        from,
        to,
    });
}

/// The host interval `kind` ([`super::host`]) as the submit thread's, if it is
/// that thread's. The window is open.
pub(super) fn from_host(kind: Host, from: Instant, to: Instant) {
    if !crate::pipe::on_a_worker() {
        return;
    }
    let (sub, what) = match kind {
        Host::Release => (Sub::Release, ""),
        Host::MemBefore => {
            let (what, ns) = PART.with(|p| p.replace(("", 0)));
            return push(Sub::MemBefore, what, ns, from, to);
        }
        Host::Hook => (Sub::Hook, "tex"),
        Host::RingEarly => (Sub::Hook, "ring_dma"),
        Host::BindSparse => (Sub::Qsub, "bind_sparse"),
        Host::QsubLock => (Sub::Qsub, "lock"),
        Host::QsubCall => (Sub::Qsub, ""),
        Host::PresentKhr => (Sub::Present, "khr"),
        Host::PresentGate => (Sub::Present, "gate"),
        Host::WaitPending => (Sub::Wait, "pending"),
    };
    push(sub, what, 0, from, to);
}

/// The spans of one thread as what it did at each moment: the innermost span
/// there. In order, none over another, neighbours alike joined.
pub(crate) fn flat(mut spans: Vec<SubSpan<u64>>) -> Vec<SubSpan<u64>> {
    spans.retain(|s| s.to > s.from);
    // Outer before inner.
    spans.sort_by_key(|s| (s.from, std::cmp::Reverse(s.to), s.state));
    let mut out: Vec<SubSpan<u64>> = Vec::with_capacity(spans.len() * 2);
    let mut emit = |s: &SubSpan<u64>, from: u64, to: u64| {
        if to <= from {
            return;
        }
        match out.last_mut() {
            Some(l)
                if l.to == from && (l.state, l.what, l.what_ns) == (s.state, s.what, s.what_ns) =>
            {
                l.to = to
            }
            _ => out.push(SubSpan { from, to, ..*s }),
        }
    };
    let mut open: Vec<SubSpan<u64>> = Vec::new();
    let mut at = 0;
    for mut s in spans {
        while let Some(top) = open.last().copied()
            && top.to <= s.from
        {
            emit(&top, at, top.to);
            at = at.max(top.to);
            open.pop();
        }
        if let Some(top) = open.last() {
            emit(top, at, s.from);
            // (Two clock reads apart, never more: a call ends in its caller.)
            s.to = s.to.min(top.to);
        }
        at = s.from;
        open.push(s);
    }
    while let Some(top) = open.pop() {
        emit(&top, at, top.to);
        at = at.max(top.to);
    }
    out
}

/// `spans` ([`flat`]) over `[a, b)`, in ticks a state.
fn over(spans: &[SubSpan<u64>], a: u64, b: u64, into: &mut BTreeMap<Sub, u64>) {
    let first = spans.partition_point(|s| s.to <= a);
    for s in spans[first..].iter().take_while(|s| s.from < b) {
        *into.entry(s.state).or_default() += s.to.min(b) - s.from.max(a);
    }
}

/// `spans` while the card was dry, by state and part, in ticks. `items`: by
/// start.
pub(crate) fn dry_parts(
    items: &[Item],
    spans: &[SubSpan<u64>],
) -> BTreeMap<(Sub, &'static str), u64> {
    let mut out = BTreeMap::new();
    let mut busy_to = items.first().map_or(0, |i| i.start);
    for it in items {
        if it.start > busy_to {
            let first = spans.partition_point(|s| s.to <= busy_to);
            for s in spans[first..].iter().take_while(|s| s.from < it.start) {
                *out.entry((s.state, s.what)).or_default() +=
                    s.to.min(it.start) - s.from.max(busy_to);
            }
        }
        busy_to = busy_to.max(it.end);
    }
    out
}

/// A row of [`late`]: the late gaps that one kind of work ended.
#[derive(Default, Debug)]
pub(crate) struct Late {
    pub(crate) gaps: usize,
    /// Ticks the card stood dry before the submit call began, and the submit
    /// thread's states in them.
    pub(crate) dry: u64,
    pub(crate) in_dry: BTreeMap<Sub, u64>,
    /// Ticks from the last submit call's return to this one's start, and the
    /// states in them.
    pub(crate) quiet: u64,
    pub(crate) in_quiet: BTreeMap<Sub, u64>,
}

/// What the submit thread did before each submission that came late, by the
/// kind of work (`list`: the title's). `items`: by start.
pub(crate) fn late(items: &[Item], spans: &[SubSpan<u64>]) -> BTreeMap<&'static str, Late> {
    let mut calls: Vec<(u64, u64)> = items.iter().filter_map(|i| i.sub).collect();
    calls.sort_unstable_by_key(|c| c.1);
    let mut rows: BTreeMap<&'static str, Late> = BTreeMap::new();
    let mut busy_to = items.first().map_or(0, |i| i.start);
    for it in items {
        if let Some((call, _)) = it.sub
            && it.start > busy_to
            && call > busy_to
        {
            let to = call.min(it.start);
            // The last call that had returned by then.
            let before = calls[..calls.partition_point(|c| c.1 <= call)].last();
            let r = rows.entry(it.kind.map_or("list", Kind::name)).or_default();
            r.gaps += 1;
            r.dry += to - busy_to;
            over(spans, busy_to, to, &mut r.in_dry);
            if let Some(&(_, back)) = before {
                r.quiet += call - back;
                over(spans, back, call, &mut r.in_quiet);
            }
        }
        busy_to = busy_to.max(it.end);
    }
    rows
}

/// The window's log lines: the submit thread's states in all, before each kind
/// of late work, and (`each`) one by one from 0.02 ms, on the timeline's own
/// clock (`t0`: its 0).
pub(crate) fn report(
    items: &[Item],
    spans: &[SubSpan<u64>],
    (lo, hi): (u64, u64),
    t0: u64,
    period_ns: f64,
    each: bool,
) {
    let ms = |t: u64| t as f64 * period_ns / 1e6;
    let text = |m: &BTreeMap<Sub, u64>| {
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(*e.1));
        v.iter()
            .map(|(s, t)| format!("{}={:.1}", s.name(), ms(**t)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    if each {
        for s in spans.iter().filter(|s| ms(s.to - s.from) >= 0.02) {
            let at = (s.from as f64 - t0 as f64) * period_ns / 1e6;
            let len = ms(s.to - s.from);
            tracing::info!("vk card timeline: {at:9.2} {len:7.2} {}", s.label());
        }
    }
    let mut all = BTreeMap::new();
    over(spans, lo, hi, &mut all);
    tracing::info!(
        "vk card gap attribution: the submit thread in the window (ms, innermost state): {}",
        text(&all)
    );
    let mut parts: Vec<_> = dry_parts(items, spans).into_iter().collect();
    parts.sort_by_key(|p| std::cmp::Reverse(p.1));
    let parts: Vec<String> = parts
        .iter()
        .filter(|p| ms(p.1) >= 0.05)
        .map(|((s, what), t)| format!("{}({what})={:.1}", s.name(), ms(*t)))
        .collect();
    tracing::info!(
        "vk card gap attribution: the submit thread while the card was dry, by part (ms): {}",
        parts.join(" ")
    );
    for (name, r) in late(items, spans) {
        tracing::info!(
            "vk card gap attribution:   late {name}: {} gaps, card dry {:.1} ms: {}; no submission for {:.1} ms before them: {}",
            r.gaps,
            ms(r.dry),
            text(&r.in_dry),
            ms(r.quiet),
            text(&r.in_quiet)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sp(state: Sub, from: u64, to: u64) -> SubSpan<u64> {
        SubSpan {
            state,
            what: "",
            what_ns: 0,
            from,
            to,
        }
    }

    fn it(kind: Option<Kind>, start: u64, end: u64, sub: (u64, u64)) -> Item {
        Item {
            start,
            end,
            kind,
            q: Some(0),
            ahead: Some(0),
            sub: Some(sub),
            name: String::new(),
            detail: String::new(),
            calls: 0,
            waits: Vec::new(),
            signal: None,
        }
    }

    #[test]
    fn vk_cpu_p99_the_submit_threads_innermost_state_wins() {
        use Sub::*;
        // As noted: inner spans end, and so are noted, first.
        let got = flat(vec![
            sp(IdleWaitTitle, 0, 100),
            sp(Wake, 100, 105),
            sp(Qsub, 150, 170),
            sp(MemBefore, 120, 180),
            sp(Hook, 180, 200),
            sp(Release, 110, 230),
            sp(Job, 105, 240),
            sp(Qsub, 50, 50),
            sp(IdleWaitTitle, 240, 300),
        ]);
        let want = [
            (IdleWaitTitle, 0, 100),
            (Wake, 100, 105),
            (Job, 105, 110),
            (Release, 110, 120),
            (MemBefore, 120, 150),
            (Qsub, 150, 170),
            (MemBefore, 170, 180),
            (Hook, 180, 200),
            (Release, 200, 230),
            (Job, 230, 240),
            (IdleWaitTitle, 240, 300),
        ];
        assert_eq!(got, want.map(|(s, a, b)| sp(s, a, b)));
    }

    /// Two late ring copies: one the title was late for, one the submit thread.
    #[test]
    fn vk_cpu_p99_late_work_is_told_by_the_submit_threads_state() {
        use Sub::*;
        let spans = flat(vec![
            sp(IdleWaitTitle, 10, 100),
            sp(MemBefore, 200, 290),
            sp(Job, 100, 400),
        ]);
        let items = [
            it(None, 0, 40, (0, 5)),
            it(Some(Kind::RingDma), 120, 200, (110, 115)),
            it(Some(Kind::RingDma), 310, 320, (300, 305)),
            // Submitted in time: it waited for something else.
            it(Some(Kind::Prelude), 400, 410, (306, 308)),
        ];
        let rows = late(&items, &spans);
        assert_eq!(rows.len(), 1);
        let r = &rows["[tx:ring_dma]"];
        assert_eq!((r.gaps, r.dry), (2, 70 + 100));
        assert_eq!(r.in_dry[&IdleWaitTitle], 60);
        assert_eq!(r.in_dry[&MemBefore], 90);
        assert_eq!(r.in_dry[&Job], 10 + 10);
        assert_eq!(r.quiet, 105 + 185);
        assert_eq!(r.in_quiet[&IdleWaitTitle], 90);
        let part = |s, what| SubSpan { what, ..s };
        let spans = flat(vec![
            part(sp(Release, 40, 130), "begin"),
            part(sp(MemBefore, 50, 60), "fill"),
            sp(IdleWaitTitle, 200, 250),
            part(sp(Release, 260, 500), "begin"),
        ]);
        let want = [
            ((IdleWaitTitle, ""), 50),
            ((Release, "begin"), 10 + 60 + 50 + 80),
            ((MemBefore, "fill"), 10),
        ];
        assert_eq!(dry_parts(&items, &spans), BTreeMap::from(want));
        report(&items, &spans, (0, 400), 0, 1e6, true);
    }

    /// The worker's jobs and idle time are noted in the window, and nothing
    /// from another thread or outside the window.
    #[test]
    fn vk_gpu_p99_the_submit_threads_spans_are_noted_in_the_window() {
        use crate::pipe::{JobKind, PipeQueue};
        use std::time::Duration;
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let q = PipeQueue::new("sub-test", 4, || {}).unwrap();
        let job = || -> crate::pipe::PipeJob {
            Box::new(|| {
                let t = Instant::now();
                std::thread::sleep(Duration::from_millis(3));
                mem_part("fill", 2_000_000);
                super::super::host(Host::MemBefore, t);
                Ok(())
            })
        };
        q.push(job(), JobKind::Flush);
        q.drain();
        assert!(state().subs.is_empty(), "no window");
        super::super::test_open(&k.dev);
        std::thread::sleep(Duration::from_millis(5));
        q.push(job(), JobKind::Flush);
        q.push(Box::new(|| Ok(())), JobKind::Present);
        q.drain();
        // Not the submit thread.
        super::super::host(Host::Hook, Instant::now());
        super::super::close();
        drop(q);
        let got = super::super::take().expect("a clock").subs;
        super::super::shutdown(&k.dev.device);
        let of = |s: Sub| got.iter().filter(|g| g.state == s).collect::<Vec<_>>();
        assert_eq!(of(Sub::MemBefore).len(), 1);
        assert_eq!(of(Sub::MemBefore)[0].label(), "sub:mem_before(fill:2.00)");
        assert_eq!(of(Sub::Job)[0].what, "flush");
        assert_eq!(of(Sub::Present)[0].what, "job");
        assert!(of(Sub::Hook).is_empty());
        let idle = of(Sub::IdleWaitTitle)[0];
        assert!(idle.to - idle.from >= Duration::from_millis(5));
        k.vvl_check().unwrap();
    }
}
