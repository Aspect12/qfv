//! Which DLSS feature an upscaling goes to, and when the other one's NGX
//! resources are freed: Super Resolution and Ray Reconstruction never exist
//! at the same time, and neither is made while the card has no room for it.
//!
//! **Why** (the 12-25 playtest, an RTX 5070 Ti at 4K): turning RR on took the
//! card from 23 to 152 ms a frame, and turning it off again left SR at 94 ms.
//! What follows is from that log and Streamline 2.14.16's public source; that
//! the time went to demoted NGX memory is inferred, not measured.
//!
//! - NGX allocates its features itself. Streamline passes it no allocation
//!   callback on Vulkan, so they have WDDM's default priority (0.5), under
//!   our image arena's (0.75): on a full card WDDM demotes them early, and a
//!   network reading its own buffers over PCIe takes 100 ms and more. RR was
//!   made beside SR, on a card at 92 % of its budget. So room is made first
//!   (`victory_vk::mem::set_feature_reserve`), and RR is refused if none
//!   comes.
//! - RR was freed only after 600 SR evaluations (a minute at 10 fps), so SR
//!   was made beside it on the same full card. Streamline keeps one NGX
//!   parameter block for all its features, too: RR leaves
//!   `DLSS.Denoise.Mode` on in it until `slFreeResources(1001)`, and SR was
//!   made with that still set. So RR is freed before SR is made.
//! - Streamline frees a feature it makes again (a new preset, mode or output
//!   size) some presents later, but it never sees ours (manual hooking): the
//!   old one stayed for good. So we free it ourselves first.
//!
//! A feature may be freed once no list that names it is left. The few
//! upscalings until then are plain scalings ([`Go::Bridge`]).
//!
//! No Vulkan, no Streamline and no clock here: [`Switcher::step`] is given
//! what it needs to know, and its caller (`super::turn`) does what it says.

/// A DLSS feature, as an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    Sr = 0,
    Rr = 1,
}

impl Feature {
    fn other(self) -> Feature {
        match self {
            Feature::Sr => Feature::Rr,
            Feature::Rr => Feature::Sr,
        }
    }
}

/// What Streamline makes a feature again for: the mode, the output size and
/// the preset.
pub type Key = (u32, [u32; 2], u32);

/// What this upscaling would go to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// DLSS is off: nothing is evaluated, both features go.
    Nothing,
    Sr,
    /// RR is on and has its guides and camera.
    Rr,
    /// RR is on, but this upscaling has no guides or camera.
    RrMissed,
}

/// What the switcher is told of one upscaling.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub want: Want,
    /// What each feature would be made with now.
    pub keys: [Key; 2],
    /// No list, recorded or running, names the feature.
    pub idle: [bool; 2],
    /// The card has room for the feature (asked only when it matters).
    pub room: [bool; 2],
}

/// Where the upscaling goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Go {
    Evaluate(Feature),
    /// A plain scaling: a feature is on its way out.
    Bridge,
    /// Nothing ([`Want::Nothing`]).
    Nothing,
}

/// Why RR was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    NoRoom,
    ListsHeld,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    /// To be freed now, before anything is evaluated.
    pub free: [bool; 2],
    pub go: Go,
    /// Room is to be made for this feature.
    pub reserve: Option<Feature>,
    /// RR was refused in this step.
    pub refused: Option<Refused>,
}

/// Upscalings RR may wait for room (SR runs meanwhile): about 6 s.
pub const RR_ROOM_WAIT: u32 = 240;
/// Upscalings SR may wait for room (plain scalings meanwhile). SR is made
/// after that whatever the room: it has no stand-in as good.
pub const SR_ROOM_WAIT: u32 = 60;
/// Upscalings a feature's lists may take to go.
pub const LISTS_WAIT: u32 = 60;
/// Misses in a row bridged while RR stays; then SR is made.
pub const MISS_BRIDGE: u32 = 4;
/// After a switch to SR for misses: hits in a row before RR is made again.
pub const RETURN_AFTER: u32 = 120;
/// RR evaluations in a row that may fail.
pub const FAILURES: u32 = 3;

#[derive(Debug)]
pub struct Switcher {
    /// The features that may hold NGX resources, and what they were made with.
    live: [Option<Key>; 2],
    lists_wait: u32,
    room_wait: u32,
    misses: u32,
    /// Hits still to come before RR is made again.
    cooldown: u32,
    failures: u32,
    refused: Option<Refused>,
}

impl Default for Switcher {
    fn default() -> Self {
        Switcher::new()
    }
}

impl Switcher {
    pub const fn new() -> Self {
        Switcher {
            live: [None; 2],
            lists_wait: 0,
            room_wait: 0,
            misses: 0,
            cooldown: 0,
            failures: 0,
            refused: None,
        }
    }

    pub fn live(&self, f: Feature) -> bool {
        self.live[f as usize].is_some()
    }

    /// Whether `f` would have to be made for an evaluation with `key`.
    pub fn to_make(&self, f: Feature, key: Key) -> bool {
        self.live[f as usize] != Some(key)
    }

    /// The card memory that goes back before `f` is made: RR takes SR's place,
    /// and [`Switcher::step`] never makes it while SR is still there. `said`
    /// answers NGX's own figure for SR at an output size (0: none). Nothing is
    /// counted for SR, which may be made beside an RR whose lists do not go.
    pub fn freed_before(&self, f: Feature, said: impl Fn([u32; 2]) -> u64) -> u64 {
        match (f, self.live[Feature::Sr as usize]) {
            (Feature::Rr, Some((_, output, _))) => releasable(Feature::Sr, output, said(output)),
            _ => 0,
        }
    }

    /// Everything was freed elsewhere (the title's upscaler was destroyed).
    pub fn freed_all(&mut self) {
        *self = Switcher::new();
    }

    /// RR may be tried again (its switch was touched).
    pub fn retry(&mut self) {
        self.refused = None;
        self.failures = 0;
        self.room_wait = 0;
        self.lists_wait = 0;
        self.cooldown = 0;
        self.misses = 0;
    }

    /// An RR upscaling was recorded, or was not. Returns the refusal once
    /// [`FAILURES`] in a row failed.
    pub fn rr_result(&mut self, ok: bool) -> Option<Refused> {
        if ok {
            self.failures = 0;
            return None;
        }
        self.failures += 1;
        (self.failures >= FAILURES).then(|| self.refuse(Refused::Failed))
    }

    fn refuse(&mut self, why: Refused) -> Refused {
        self.refused = Some(why);
        self.room_wait = 0;
        self.lists_wait = 0;
        why
    }

    pub fn step(&mut self, s: &Seen) -> Step {
        let mut out = Step {
            free: [false; 2],
            go: Go::Nothing,
            reserve: None,
            refused: None,
        };
        match s.want {
            Want::Nothing => {
                self.misses = 0;
                self.cooldown = 0;
                self.lists_wait = 0;
                self.room_wait = 0;
                for i in 0..2 {
                    if self.live[i].is_some() && s.idle[i] {
                        self.live[i] = None;
                        out.free[i] = true;
                    }
                }
            }
            Want::Rr if self.refused.is_none() => {
                self.misses = 0;
                if !self.live(Feature::Rr) && self.cooldown > 0 {
                    self.cooldown -= 1;
                    self.make(Feature::Sr, s, &mut out);
                } else {
                    self.make(Feature::Rr, s, &mut out);
                }
            }
            Want::RrMissed if self.live(Feature::Rr) && self.refused.is_none() => {
                self.misses += 1;
                if self.misses <= MISS_BRIDGE {
                    out.go = Go::Bridge;
                } else {
                    self.cooldown = RETURN_AFTER;
                    self.make(Feature::Sr, s, &mut out);
                }
            }
            Want::RrMissed => {
                if self.cooldown > 0 {
                    self.cooldown = RETURN_AFTER;
                }
                self.make(Feature::Sr, s, &mut out);
            }
            Want::Sr | Want::Rr => self.make(Feature::Sr, s, &mut out),
        }
        out
    }

    /// The upscaling goes to `f`, once what is in its way has gone and there
    /// is room for it.
    fn make(&mut self, f: Feature, s: &Seen, out: &mut Step) {
        let (i, o) = (f as usize, f.other() as usize);
        if self.live[i] == Some(s.keys[i]) && self.live[o].is_none() {
            self.lists_wait = 0;
            self.room_wait = 0;
            out.go = Go::Evaluate(f);
            return;
        }
        // RR waits for room while SR still runs; it takes SR's place, so what
        // SR gives back is room too ([`Switcher::freed_before`]).
        let waits = |w: &mut u32, most: u32| {
            *w += 1;
            *w <= most
        };
        if f == Feature::Rr && self.live[i].is_none() && !s.room[i] {
            // Without SR to run meanwhile the picture is plain scalings.
            let most = if self.live[o] == Some(s.keys[o]) {
                RR_ROOM_WAIT
            } else {
                SR_ROOM_WAIT
            };
            if waits(&mut self.room_wait, most) {
                out.reserve = Some(f);
                self.make_sr_meanwhile(s, out);
            } else {
                out.refused = Some(self.refuse(Refused::NoRoom));
                self.make(Feature::Sr, s, out);
            }
            return;
        }
        // The other feature, and this one if it is to be made again.
        for k in [o, i] {
            if self.live[k].is_none() || (k == i && self.live[k] == Some(s.keys[k])) {
                continue;
            }
            if s.idle[k] {
                self.live[k] = None;
                out.free[k] = true;
            } else if waits(&mut self.lists_wait, LISTS_WAIT) {
                // Room already made is not given away while the lists go.
                out.reserve = self.live[i].is_none().then_some(f);
                out.go = Go::Bridge;
                return;
            } else if f == Feature::Rr {
                out.refused = Some(self.refuse(Refused::ListsHeld));
                self.make(Feature::Sr, s, out);
                return;
            }
            // SR goes on beside what does not go; its free is tried again.
        }
        if self.live[i].is_none() && f == Feature::Sr && !s.room[i] {
            // What was freed in this step is not in the card's figures yet.
            if waits(&mut self.room_wait, SR_ROOM_WAIT) {
                out.reserve = Some(f);
                out.go = Go::Bridge;
                return;
            }
        }
        self.room_wait = 0;
        if self.live[o].is_none() {
            self.lists_wait = 0;
        }
        self.live[i] = Some(s.keys[i]);
        out.go = Go::Evaluate(f);
    }

    /// SR while RR waits for room: only if it is there already. Making it
    /// would take the room RR waits for.
    fn make_sr_meanwhile(&mut self, s: &Seen, out: &mut Step) {
        let i = Feature::Sr as usize;
        out.go = if self.live[i] == Some(s.keys[i]) {
            Go::Evaluate(Feature::Sr)
        } else {
            Go::Bridge
        };
    }
}

/// The card's fill (per mille of its budget) a feature may take it to. The
/// textures' high watermark is 900, and `VramPressure::High` begins at 950.
pub const ROOM_PM: u64 = 930;

/// Whether `need` bytes more fit a card with `usage` of `budget` in use
/// (0: no figure, so they do), once `freed` of those in use are given back.
pub fn room_for(usage: u64, budget: u64, freed: u64, need: u64) -> bool {
    let usage = usage.saturating_sub(freed);
    budget == 0 || usage.saturating_add(need).saturating_mul(1000) <= budget.saturating_mul(ROOM_PM)
}

/// The card memory `f` takes at `output`, if NGX has not said (`said`, its
/// own figure for the feature in use, 0: none). RR at 3840x2160 said 452 MB;
/// SR's transformer models take less.
pub fn footprint(f: Feature, output: [u32; 2], said: u64) -> u64 {
    if said > 0 {
        return said + said / 8;
    }
    estimate(f, output).max(96 * MB)
}

/// The card memory freeing `f`, made for `output`, gives back: NGX's own
/// figure or the estimate, without the margins [`footprint`] adds.
fn releasable(f: Feature, output: [u32; 2], said: u64) -> u64 {
    if said > 0 { said } else { estimate(f, output) }
}

const MB: u64 = 1 << 20;

fn estimate(f: Feature, output: [u32; 2]) -> u64 {
    let at_4k = match f {
        Feature::Sr => 360 * MB,
        Feature::Rr => 510 * MB,
    };
    let px = u64::from(output[0]) * u64::from(output[1]);
    at_4k * px / (3840 * 2160)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Feature::{Rr, Sr};

    const K: [Key; 2] = [(1, [3840, 2160], 13), (1, [3840, 2160], 0)];

    fn seen(want: Want) -> Seen {
        Seen {
            want,
            keys: K,
            idle: [true; 2],
            room: [true; 2],
        }
    }

    /// Steps `s`, checking what must hold after any step.
    fn step(w: &mut Switcher, s: &Seen) -> Step {
        let before = w.live;
        let r = w.step(s);
        for i in 0..2 {
            assert!(!r.free[i] || (before[i].is_some() && s.idle[i]), "{r:?}");
        }
        if let Go::Evaluate(f) = r.go {
            assert!(w.live(f));
            assert_eq!(w.live[f as usize], Some(s.keys[f as usize]));
        }
        r
    }

    fn running(f: Feature) -> Switcher {
        let mut w = Switcher::new();
        let want = if f == Sr { Want::Sr } else { Want::Rr };
        assert_eq!(step(&mut w, &seen(want)).go, Go::Evaluate(f));
        w
    }

    #[test]
    fn rr_on_frees_sr_before_rr_is_made() {
        let mut w = running(Sr);
        // SR's lists still run: plain scalings, nothing freed or made.
        let mut s = seen(Want::Rr);
        s.idle[Sr as usize] = false;
        for _ in 0..3 {
            let r = step(&mut w, &s);
            assert_eq!((r.go, r.free), (Go::Bridge, [false; 2]));
            assert!(!w.live(Rr));
        }
        let r = step(&mut w, &seen(Want::Rr));
        assert_eq!((r.go, r.free), (Go::Evaluate(Rr), [true, false]));
        assert!(!w.live(Sr));
        assert_eq!(step(&mut w, &seen(Want::Rr)).free, [false; 2]);
    }

    #[test]
    fn rr_off_frees_rr_before_sr_is_made() {
        let mut w = running(Rr);
        let mut s = seen(Want::Sr);
        s.idle[Rr as usize] = false;
        assert_eq!(step(&mut w, &s).go, Go::Bridge);
        assert!(!w.live(Sr));
        let r = step(&mut w, &seen(Want::Sr));
        assert_eq!((r.go, r.free), (Go::Evaluate(Sr), [false, true]));
        assert!(!w.live(Rr));
    }

    #[test]
    fn dlss_off_frees_what_runs_once_its_lists_are_gone() {
        for f in [Sr, Rr] {
            let mut w = running(f);
            let mut s = seen(Want::Nothing);
            s.idle[f as usize] = false;
            assert_eq!(step(&mut w, &s).free, [false; 2]);
            let r = step(&mut w, &seen(Want::Nothing));
            assert_eq!(r.go, Go::Nothing);
            assert!(r.free[f as usize] && !w.live(f));
            assert_eq!(step(&mut w, &seen(Want::Nothing)).free, [false; 2]);
        }
    }

    /// The playtest's toggles, over and over: never two features at once.
    #[test]
    fn toggling_never_holds_both_features() {
        let mut w = Switcher::new();
        for round in 0..40u32 {
            let want = [Want::Sr, Want::Rr, Want::Sr, Want::Nothing][round as usize % 4];
            for frame in 0..6 {
                let mut s = seen(want);
                s.idle = [frame >= 3; 2];
                step(&mut w, &s);
                assert!(!(w.live(Sr) && w.live(Rr)), "round {round}, frame {frame}");
            }
        }
    }

    #[test]
    fn a_new_preset_or_size_frees_the_old_feature_first() {
        for f in [Sr, Rr] {
            let mut w = running(f);
            let mut s = seen(if f == Sr { Want::Sr } else { Want::Rr });
            s.keys[f as usize].2 = 5;
            assert!(w.to_make(f, s.keys[f as usize]));
            s.idle[f as usize] = false;
            assert_eq!(step(&mut w, &s).go, Go::Bridge);
            s.idle[f as usize] = true;
            let r = step(&mut w, &s);
            assert_eq!(r.go, Go::Evaluate(f));
            assert!(r.free[f as usize]);
            assert_eq!(step(&mut w, &s).free, [false; 2]);
        }
    }

    #[test]
    fn rr_waits_for_room_while_sr_runs_then_is_refused() {
        let mut w = running(Sr);
        let mut s = seen(Want::Rr);
        s.room[Rr as usize] = false;
        for _ in 0..RR_ROOM_WAIT {
            let r = step(&mut w, &s);
            assert_eq!((r.go, r.reserve), (Go::Evaluate(Sr), Some(Rr)));
        }
        let r = step(&mut w, &s);
        assert_eq!(r.refused, Some(Refused::NoRoom));
        assert_eq!((r.go, r.reserve), (Go::Evaluate(Sr), None));
        // It stays refused, room or not, and says so once.
        let r = step(&mut w, &seen(Want::Rr));
        assert_eq!((r.go, r.refused), (Go::Evaluate(Sr), None));
        // Until the switch is touched.
        w.retry();
        assert_eq!(step(&mut w, &seen(Want::Rr)).go, Go::Evaluate(Rr));
    }

    /// RR on from the start, or SR's preset changed meanwhile: no SR runs
    /// while RR waits, so the wait is the short one.
    #[test]
    fn rr_waits_less_when_no_sr_runs() {
        let mut other_preset = running(Sr);
        let mut s = seen(Want::Rr);
        s.room[Rr as usize] = false;
        s.keys[Sr as usize].2 = 5;
        for w in [&mut Switcher::new(), &mut other_preset] {
            for _ in 0..SR_ROOM_WAIT {
                let r = step(w, &s);
                assert_eq!((r.go, r.reserve), (Go::Bridge, Some(Rr)));
            }
            let r = step(w, &s);
            assert_eq!((r.go, r.refused), (Go::Evaluate(Sr), Some(Refused::NoRoom)));
        }
    }

    #[test]
    fn rr_is_made_when_the_room_comes() {
        let mut w = running(Sr);
        let mut s = seen(Want::Rr);
        s.room[Rr as usize] = false;
        assert_eq!(step(&mut w, &s).reserve, Some(Rr));
        // The room is held while SR's lists go.
        s.room[Rr as usize] = true;
        s.idle[Sr as usize] = false;
        let r = step(&mut w, &s);
        assert_eq!((r.go, r.reserve), (Go::Bridge, Some(Rr)));
        let r = step(&mut w, &seen(Want::Rr));
        assert_eq!((r.go, r.reserve), (Go::Evaluate(Rr), None));
    }

    #[test]
    fn sr_is_made_in_the_end_whatever_the_room() {
        let mut w = Switcher::new();
        let mut s = seen(Want::Sr);
        s.room = [false; 2];
        for _ in 0..SR_ROOM_WAIT {
            let r = step(&mut w, &s);
            assert_eq!((r.go, r.reserve), (Go::Bridge, Some(Sr)));
        }
        assert_eq!(step(&mut w, &s).go, Go::Evaluate(Sr));
    }

    /// Lists that never go do not stop the picture: SR goes on, and RR's
    /// resources go as soon as they can.
    #[test]
    fn lists_that_stay_stop_neither_way() {
        let mut w = running(Rr);
        let mut s = seen(Want::Sr);
        s.idle[Rr as usize] = false;
        for _ in 0..LISTS_WAIT {
            assert_eq!(step(&mut w, &s).go, Go::Bridge);
        }
        for _ in 0..3 {
            assert_eq!(step(&mut w, &s).go, Go::Evaluate(Sr));
        }
        assert_eq!(step(&mut w, &seen(Want::Sr)).free, [false, true]);

        let mut w = running(Sr);
        let mut s = seen(Want::Rr);
        s.idle[Sr as usize] = false;
        for _ in 0..LISTS_WAIT {
            assert_eq!(step(&mut w, &s).go, Go::Bridge);
        }
        let r = step(&mut w, &s);
        assert_eq!(r.refused, Some(Refused::ListsHeld));
        assert_eq!(r.go, Go::Evaluate(Sr));
    }

    #[test]
    fn a_few_misses_are_bridged_and_many_do_not_thrash() {
        let mut w = running(Rr);
        for _ in 0..MISS_BRIDGE {
            assert_eq!(step(&mut w, &seen(Want::RrMissed)).go, Go::Bridge);
        }
        assert_eq!(step(&mut w, &seen(Want::Rr)).go, Go::Evaluate(Rr));
        for _ in 0..MISS_BRIDGE {
            step(&mut w, &seen(Want::RrMissed));
        }
        let r = step(&mut w, &seen(Want::RrMissed));
        assert_eq!((r.go, r.free), (Go::Evaluate(Sr), [false, true]));
        // Hits and misses by turns: SR stays.
        for i in 0..1000 {
            let want = if i % 50 == 0 {
                Want::RrMissed
            } else {
                Want::Rr
            };
            assert_eq!(step(&mut w, &seen(want)).go, Go::Evaluate(Sr), "{i}");
        }
        w.cooldown = RETURN_AFTER;
        for _ in 0..RETURN_AFTER {
            assert_eq!(step(&mut w, &seen(Want::Rr)).go, Go::Evaluate(Sr));
        }
        assert_eq!(step(&mut w, &seen(Want::Rr)).go, Go::Evaluate(Rr));
    }

    /// A miss before RR was ever made is SR's, with no wait after it.
    #[test]
    fn misses_before_rr_is_made_do_not_delay_it() {
        let mut w = running(Sr);
        assert_eq!(step(&mut w, &seen(Want::RrMissed)).go, Go::Evaluate(Sr));
        assert_eq!(step(&mut w, &seen(Want::Rr)).go, Go::Evaluate(Rr));
    }

    #[test]
    fn rr_that_keeps_failing_is_refused_and_freed() {
        let mut w = running(Rr);
        assert_eq!(w.rr_result(false), None);
        assert_eq!(w.rr_result(true), None);
        assert_eq!(w.rr_result(false), None);
        assert_eq!(w.rr_result(false), None);
        assert_eq!(w.rr_result(false), Some(Refused::Failed));
        let r = step(&mut w, &seen(Want::Rr));
        assert_eq!((r.go, r.free), (Go::Evaluate(Sr), [false, true]));
    }

    #[test]
    fn the_playtests_card_had_no_room_for_rr() {
        let need = footprint(Rr, [3840, 2160], 0);
        assert!(need >= 452 * MB, "NGX's own figure at this size");
        assert!(!room_for(13_721 * MB, 14_900 * MB, 0, need));
        // Where the textures' eviction to the low line takes it.
        let b = victory_mem::Budget {
            device_usage: 13_721 * MB,
            device_budget: 14_900 * MB - need,
            ..Default::default()
        };
        let pressure = b.headroom(&victory_mem::Watermarks::DEFAULT).pressure;
        assert!(room_for(13_721 * MB - pressure, 14_900 * MB, 0, need));
        // No figure: never in the way.
        assert!(room_for(5, 0, 0, u64::MAX));
        assert!(!room_for(5, 10, 0, u64::MAX));
    }

    /// A switch in the menu with 1,460 MB free: RR was refused for some 99 MB,
    /// with SR's 455 MB about to go.
    #[test]
    fn what_sr_gives_back_is_room_for_rr() {
        let (usage, budget) = (13_526 * MB, 14_986 * MB);
        let need = footprint(Rr, K[Rr as usize].1, 0);
        assert!(!room_for(usage, budget, 0, need));
        assert!(room_for(usage - 100 * MB, budget, 0, need));

        let mut w = running(Sr);
        assert_eq!(w.freed_before(Rr, |_| 455 * MB), 455 * MB);
        for said in [0, 455 * MB] {
            let freed = w.freed_before(Rr, |_| said);
            assert!(room_for(usage, budget, freed, need), "{said}");
            // It is no free pass: a fuller card still has no room.
            assert!(!room_for(usage + 500 * MB, budget, freed, need));
        }
        // SR is freed in the very step that makes RR.
        let mut s = seen(Want::Rr);
        s.room[Rr as usize] = room_for(usage, budget, w.freed_before(Rr, |_| 0), need);
        let r = step(&mut w, &s);
        assert_eq!((r.go, r.free), (Go::Evaluate(Rr), [true, false]));
        // With no SR there is nothing to count, nor for SR itself.
        assert_eq!(w.freed_before(Rr, |_| 455 * MB), 0);
        assert_eq!(w.freed_before(Sr, |_| 455 * MB), 0);
        assert_eq!(Switcher::new().freed_before(Rr, |_| 455 * MB), 0);
        assert_eq!(running(Sr).freed_before(Sr, |_| 455 * MB), 0);
    }

    /// What comes back is never counted for more than NGX says, and follows
    /// the size SR was made for, not the one RR is wanted at.
    #[test]
    fn what_sr_gives_back_has_no_margin() {
        assert!(releasable(Sr, [3840, 2160], 800) < footprint(Sr, [3840, 2160], 800));
        assert!(releasable(Sr, [64, 64], 0) < footprint(Sr, [64, 64], 0));
        let mut w = Switcher::new();
        let mut s = seen(Want::Sr);
        s.keys[Sr as usize].1 = [1920, 1080];
        step(&mut w, &s);
        assert_eq!(w.freed_before(Rr, |_| 0), releasable(Sr, [1920, 1080], 0));
    }

    #[test]
    fn footprints_follow_the_output_and_ngxs_own_figure() {
        let k4 = footprint(Rr, [3840, 2160], 0);
        assert!(footprint(Rr, [1920, 1080], 0) < k4);
        assert!(footprint(Sr, [3840, 2160], 0) < k4);
        assert_eq!(footprint(Rr, [3840, 2160], 800), 900);
        assert!(footprint(Sr, [64, 64], 0) > 0);
    }
}
