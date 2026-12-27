//! Stamping some frames only (`VICTORY_VK_BUSY_STAMPS_SAMPLE`): which infos
//! are stamped, and the card's executing time from those.
//!
//! **Why.** Two more command buffers an info cost the card 0.33-0.38 ms a
//! frame (RTX 3070 Ti, 81 infos), whatever the infos do.
//!
//! **What is measured.** A window of [`BURST`] frames or more in a row is
//! stamped, one in `every` frames on the whole. What it gives is not a time
//! but a share: of the time in which the card had work of ours *queued*
//! (known for every moment, at no cost: `submit::card_idle_ns`), how much it
//! spent *executing*. [`Share`] applies the last windows' share to the queued
//! time as it passes, so the total grows evenly between windows and stands
//! still when the card has nothing.
//!
//! **Where a window counts.** The title's queues run at different distances
//! behind the CPU, so one window's infos run at different times on them. Only
//! the stretch that is known on every queue is used: from the latest of the
//! queues' first stamped begins to the earliest of their *bounds*, the begin
//! of the first info after the window (one more stamped info a queue). A
//! queue with nothing in flight when the window opened is known from then on.
//! Of that stretch, whole frames count: from one frame's first graphics info
//! to another's, as the parts of a frame are not alike. A window without one
//! makes the next ones longer.

use std::collections::VecDeque;

/// Frames in a row a window has at first: the queues are up to about a frame
/// apart, and what is left is measured.
const BURST: u64 = 2;
const BURST_MOST: u64 = 8;
/// Calls without a present that count as a frame (a loading screen's): over
/// three frames' worth.
const CALLS_A_FRAME: u64 = 64;
/// Looks kept in a window (the watcher's, some hundreds a frame).
const LOOKS_MOST: usize = 8192;

/// Which infos of a call get stamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Which {
    None,
    /// The first with command buffers, whose begin bounds the window.
    Bound,
    All,
}

/// What a stamped info says besides its time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Role {
    /// Its begin bounds the window on its queue.
    pub bound: bool,
    /// It is the first of a frame on the graphics queue.
    pub mark: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bound {
    No,
    Sent,
    At(u64),
}

/// What a window knows of one queue.
#[derive(Debug)]
struct Cover {
    /// Nothing was in flight on it when the window opened.
    from_open: bool,
    /// `(begin, end)` ticks of its stamped infos, in queue order.
    iv: Vec<(u64, u64)>,
    bound: Bound,
}

#[derive(Debug)]
struct Window {
    stamping: bool,
    /// An info of it went out without stamps, or a pair was unusable.
    void: bool,
    covers: Vec<Cover>,
    /// The begins of its frames on the graphics queue, and the last frame that
    /// got one.
    marks: Vec<u64>,
    marked: Option<u64>,
    /// `(clock, card idle)` ns at the watcher's looks.
    looks: VecDeque<(u64, u64)>,
    /// The clock less the card's ns: the least seen, as a landing is only ever
    /// seen late.
    offset: Option<i64>,
}

pub(super) struct Sampler {
    every: u64,
    burst: u64,
    next_at: u64,
    close_at: u64,
    /// The last frame number seen, the calls since it changed, and the frames
    /// those stood for.
    frame: u64,
    calls: u64,
    extra: u64,
    win: Option<Window>,
}

impl Sampler {
    pub(super) fn new(every: u64) -> Sampler {
        Sampler {
            every: every.max(1),
            burst: BURST,
            next_at: 0,
            close_at: 0,
            frame: 0,
            calls: 0,
            extra: 0,
            win: None,
        }
    }

    /// A call goes to queue `i` in frame `frame`; `idle(q)`: whether queue `q`
    /// (of `queues`) has completed all it was given. And whether the first
    /// info of the call that is stamped is its frame's first ([`Role::mark`]).
    pub(super) fn call(
        &mut self,
        i: usize,
        frame: u64,
        queues: usize,
        idle: impl Fn(usize) -> bool,
    ) -> (Which, bool) {
        self.calls += 1;
        if frame != self.frame {
            (self.frame, self.calls) = (frame, 0);
        } else if self.calls >= CALLS_A_FRAME {
            self.extra += 1;
            self.calls = 0;
        }
        let now = frame + self.extra;
        if self.win.is_none() && now >= self.next_at {
            self.close_at = now + self.burst;
            self.next_at = now + self.burst * self.every;
            self.win = Some(Window {
                stamping: true,
                void: false,
                covers: (0..queues)
                    .map(|q| Cover {
                        from_open: idle(q),
                        iv: Vec::new(),
                        bound: Bound::No,
                    })
                    .collect(),
                marks: Vec::new(),
                marked: None,
                looks: VecDeque::new(),
                offset: None,
            });
        }
        let Some(w) = &mut self.win else {
            return (Which::None, false);
        };
        w.stamping &= now < self.close_at;
        let which = if w.stamping {
            Which::All
        } else if w.covers[i].bound == Bound::No && !w.void {
            Which::Bound
        } else {
            return (Which::None, false);
        };
        (which, i == 0 && w.marked != Some(now))
    }

    /// Whether a window is open, stamping or waiting for its last pairs.
    pub(super) fn open(&self) -> bool {
        self.win.is_some()
    }

    /// The info of a call that got its frame's mark went out.
    pub(super) fn mark_sent(&mut self) {
        let now = self.frame + self.extra;
        if let Some(w) = &mut self.win {
            w.marked = Some(now);
        }
    }

    pub(super) fn bound_sent(&mut self, i: usize) {
        if let Some(w) = &mut self.win {
            w.covers[i].bound = Bound::Sent;
        }
    }

    /// The window is of no use (an info went without stamps).
    pub(super) fn void(&mut self) {
        if let Some(w) = &mut self.win {
            w.void = true;
        }
    }

    /// The stamps were switched off.
    pub(super) fn stop(&mut self) {
        if let Some(w) = &mut self.win {
            (w.stamping, w.void) = (false, true);
        }
    }

    /// The watcher looks: the clock and the card's idle time now.
    pub(super) fn look(&mut self, clock: u64, idle: u64) {
        if let Some(w) = &mut self.win {
            if w.looks.len() >= LOOKS_MOST {
                let mut keep = false;
                w.looks.retain(|_| {
                    keep = !keep;
                    keep
                });
            }
            w.looks.push_back((clock, idle));
        }
    }

    /// A pair of queue `i` landed; `at`: the clock now less its end on the
    /// card, ns.
    pub(super) fn landed(&mut self, i: usize, role: Role, pair: Option<(u64, u64)>, at: i64) {
        let Some(w) = &mut self.win else {
            return;
        };
        let Some((b, e)) = pair else {
            w.void = true;
            return;
        };
        w.offset = Some(w.offset.map_or(at, |o| o.min(at)));
        if role.mark {
            w.marks.push(b);
        }
        if role.bound {
            w.covers[i].bound = Bound::At(b);
        } else {
            w.covers[i].iv.push((b, e));
        }
    }

    /// With every pair harvested (`all_in`): the window's share, once it has
    /// one. A window that ends without is dropped.
    pub(super) fn finish(&mut self, all_in: bool, period_ns: f64) -> Option<f64> {
        let w = self.win.as_ref()?;
        let bounded = w.covers.iter().any(|c| matches!(c.bound, Bound::At(_)));
        if w.stamping || !all_in || !(bounded || w.void) {
            return None;
        }
        let w = self.win.take()?;
        if w.void {
            return None;
        }
        let share = w.share(period_ns);
        if share.is_none() {
            self.burst = (self.burst * 2).min(BURST_MOST);
        }
        share
    }
}

impl Window {
    fn share(&self, period_ns: f64) -> Option<f64> {
        let mut from: Option<u64> = None;
        let mut to: Option<u64> = None;
        for c in &self.covers {
            if !c.from_open {
                let b = c.iv.first()?.0;
                from = Some(from.map_or(b, |f| f.max(b)));
            }
            if let Bound::At(b) = c.bound {
                to = Some(to.map_or(b, |t| t.min(b)));
            }
        }
        // The whole frames in it.
        let known = |m: &&u64| from.is_none_or(|f| **m >= f) && to.is_none_or(|t| **m <= t);
        let from = *self.marks.iter().find(known)?;
        let to = *self.marks.iter().rev().find(known)?;
        let ns = |ticks: u64| ticks as f64 * period_ns;
        if to <= from {
            return None;
        }
        let mut iv: Vec<(u64, u64)> = self
            .covers
            .iter()
            .flat_map(|c| &c.iv)
            .map(|&(b, e)| (b.max(from), e.min(to)))
            .filter(|&(b, e)| b < e)
            .collect();
        iv.sort_unstable();
        let mut cur = None;
        let exec: u64 = iv.iter().map(|&(b, e)| super::merge(&mut cur, b, e)).sum();
        let idle_at = |tick: u64| self.idle_at(ns(tick) + self.offset.unwrap_or(0) as f64);
        let queued = ns(to - from) - (idle_at(to) - idle_at(from));
        // Never more than all of it (the looks are late by some us).
        (queued > 0.0).then(|| (ns(exec) / queued).min(1.0))
    }

    /// The card's idle time at `clock`, between the looks around it.
    fn idle_at(&self, clock: f64) -> f64 {
        let i = self.looks.partition_point(|&(c, _)| (c as f64) < clock);
        let at = |i: usize| self.looks.get(i).map(|&(c, v)| (c as f64, v as f64));
        match (i.checked_sub(1).and_then(at), at(i)) {
            (Some((c0, v0)), Some((c1, v1))) if c1 > c0 => {
                v0 + (v1 - v0) * (clock - c0) / (c1 - c0)
            }
            (_, Some((_, v))) | (Some((_, v)), None) => v,
            (None, None) => 0.0,
        }
    }
}

/// Executing time from queued time.
#[derive(Clone, Copy, Debug)]
pub(super) struct Share {
    /// ns executing when the card had been `queued` ns with work.
    exec: f64,
    queued: u64,
    share: Option<f64>,
}

impl Share {
    /// From `exec` ns executing at `queued` ns.
    pub(super) fn new(exec: u64, queued: u64) -> Share {
        Share {
            exec: exec as f64,
            queued,
            share: None,
        }
    }

    pub(super) fn at(&self, queued: u64) -> f64 {
        self.exec + self.share.unwrap_or(0.0) * queued.saturating_sub(self.queued) as f64
    }

    /// A window's share, from now on evened with the last ones. The first
    /// one stands for the time before it too.
    pub(super) fn add(&mut self, queued: u64, share: f64) {
        match self.share {
            None => self.share = Some(share),
            Some(old) => {
                self.exec = self.at(queued);
                self.queued = self.queued.max(queued);
                self.share = Some((old + share) / 2.0);
            }
        }
    }

    pub(super) fn percent(&self) -> f64 {
        self.share.unwrap_or(0.0) * 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const US: u64 = 1000;

    /// A card with two queues: per frame of `len` us, graphics runs
    /// `[0, gfx)` in `parts` infos and compute `[at, at + comp)`, and nothing
    /// is queued in the frame's last `idle` us. Compute runs `apart` us
    /// before graphics.
    struct Card {
        len: u64,
        gfx: u64,
        comp: (u64, u64),
        idle: u64,
        apart: u64,
    }

    /// `(estimate, truth, infos stamped)` over `frames`.
    fn run(c: &Card, every: u64, frames: u64) -> (f64, f64, u64) {
        let mut s = Sampler::new(every);
        let mut share = Share::new(0, 0);
        let base = 100_000;
        let mut stamped = 0;
        for f in 0..frames {
            let t0 = base + f * c.len;
            // Six graphics infos, two compute ones.
            let mut give = |i: usize, b: u64, e: u64| {
                let (which, mark) = s.call(i, f, 2, |_| f == 0);
                if which == Which::None {
                    return;
                }
                stamped += 1;
                let bound = which == Which::Bound;
                if bound {
                    s.bound_sent(i);
                }
                if mark {
                    s.mark_sent();
                }
                s.landed(i, Role { bound, mark }, Some((b * US, e * US)), 5_000_000);
            };
            for k in 0..6 {
                give(0, t0 + c.gfx * k / 6, t0 + c.gfx * (k + 1) / 6);
            }
            for k in 0..2 {
                let b = t0 - c.apart + c.comp.0 + c.comp.1 * k / 2;
                give(1, b, b + c.comp.1 / 2);
            }
            // The looks: where the frame's idle stretch starts and ends.
            let clock = |us: u64| us * US + 5_000_000;
            let idle = f * c.idle;
            s.look(clock(t0), idle * US);
            s.look(clock(t0 + c.len - c.idle), idle * US);
            s.look(clock(t0 + c.len), (idle + c.idle) * US);
            if let Some(x) = s.finish(true, 1.0) {
                share.add((f + 1) * (c.len - c.idle) * US, x);
            }
        }
        let at = share.at(frames * (c.len - c.idle) * US);
        // Compute's part outside graphics' stretch, by whole frames.
        let g = |us: u64| us % c.len < c.gfx;
        let co = |us: u64| {
            let x = (us + c.len + c.apart - c.comp.0) % c.len;
            x < c.comp.1
        };
        let truth = (0..c.len).filter(|&u| g(u) || co(u)).count() as u64;
        (at, (truth * frames * US) as f64, stamped)
    }

    #[test]
    fn a_sampled_total_is_the_whole_ones() {
        let cards = [
            Card {
                len: 27_000,
                gfx: 18_000,
                comp: (17_000, 4_000),
                idle: 5_000,
                apart: 0,
            },
            // Compute most of a frame ahead of graphics.
            Card {
                len: 27_000,
                gfx: 14_000,
                comp: (12_000, 6_000),
                idle: 1_000,
                apart: 11_000,
            },
            Card {
                len: 9_000,
                gfx: 8_800,
                comp: (1_000, 2_000),
                idle: 0,
                apart: 3_000,
            },
        ];
        for (i, c) in cards.iter().enumerate() {
            let (all, truth, _) = run(c, 1, 640);
            let (some, _, n16) = run(c, 16, 640);
            assert!(
                (all / truth - 1.0).abs() < 0.02,
                "card {i}: {all} of {truth}"
            );
            assert!(
                (some / truth - 1.0).abs() < 0.02,
                "card {i}: {some} of {truth}"
            );
            // One in 16, and the bounds.
            assert!(n16 * 12 < 640 * 8, "card {i}: {n16} of 5120 infos stamped");
        }
    }

    #[test]
    fn the_total_grows_with_queued_time_alone_and_never_falls() {
        let mut s = Share::new(0, 0);
        assert_eq!(s.at(500), 0.0, "nothing measured yet");
        s.add(1_000, 0.5);
        assert_eq!(
            s.at(1_000),
            500.0,
            "the first share stands for what was before"
        );
        assert_eq!(s.at(1_000), s.at(1_000), "an idle card adds nothing");
        s.add(2_000, 0.7);
        assert_eq!(s.at(2_000), 1_000.0);
        assert!((s.at(3_000) - 1_600.0).abs() < 1e-6);
        s.add(3_000, 0.0);
        assert!((s.at(3_000) - 1_600.0).abs() < 1e-6);
    }

    const PLAIN: Role = Role {
        bound: false,
        mark: false,
    };
    const BOUND: Role = Role {
        bound: true,
        mark: true,
    };

    /// Queues more than a window apart share no frame: the next is longer.
    #[test]
    fn a_window_without_a_common_frame_makes_the_next_longer() {
        let mut s = Sampler::new(4);
        assert_eq!(s.call(0, 0, 2, |_| false), (Which::All, true));
        s.mark_sent();
        assert_eq!(s.call(0, 0, 2, |_| false), (Which::All, false));
        s.landed(
            0,
            Role {
                mark: true,
                ..PLAIN
            },
            Some((0, 1_000_000)),
            0,
        );
        assert_eq!(s.call(1, 0, 2, |_| false), (Which::All, false));
        s.landed(1, PLAIN, Some((90_000_000, 91_000_000)), 0);
        assert_eq!(s.finish(true, 1.0), None);
        assert_eq!(s.call(0, 2, 2, |_| false), (Which::Bound, true));
        s.bound_sent(0);
        assert_eq!(s.call(0, 2, 2, |_| false).0, Which::None);
        assert_eq!(s.finish(false, 1.0), None, "the bound has not landed");
        s.landed(0, BOUND, Some((50_000_000, 51_000_000)), 0);
        assert_eq!(s.finish(true, 1.0), None);
        assert!(s.win.is_none() && s.burst == 2 * BURST);
        assert_eq!(s.call(0, 7, 2, |_| true).0, Which::None);
        assert_eq!(s.call(0, 8, 2, |_| true).0, Which::All);
    }

    #[test]
    fn a_window_with_an_info_missing_is_dropped() {
        let mut s = Sampler::new(4);
        s.call(0, 0, 1, |_| true);
        s.landed(0, PLAIN, Some((0, 10_000_000)), 0);
        s.void();
        assert_eq!(s.call(0, 3, 1, |_| true).0, Which::None, "no bound wanted");
        assert_eq!(s.finish(true, 1.0), None);
        assert!(s.win.is_none());
        assert_eq!(s.burst, BURST);
    }

    /// A loading screen presents nothing: its windows close all the same.
    #[test]
    fn calls_without_presents_count_as_frames() {
        let mut s = Sampler::new(4);
        let all = (0..CALLS_A_FRAME * 40)
            .filter(|_| {
                let w = s.call(0, 0, 1, |_| true).0;
                if w == Which::Bound {
                    s.bound_sent(0);
                    s.landed(0, BOUND, Some((9_000_000, 9_000_001)), 0);
                    s.finish(true, 1.0);
                }
                w == Which::All
            })
            .count() as u64;
        let frames = all / CALLS_A_FRAME;
        assert!((8..=16).contains(&frames), "{frames} of 40 frames stamped");
    }
}
