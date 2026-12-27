//! Rain that does not fall.
//!
//! Most of the seasons' wet types (rain, showers, thunder, ...) name a sky
//! preset without falling rain: the ground gets wet under a dry sky. The base
//! types of the same kinds have presets with rain, but no schedule has those.
//!
//! After the title's weather update, the wet types on screen (from, to, and
//! that of a script's timed change) borrow the preset and the atmosphere of
//! their base type, and the override of the falling rain, which is negative
//! while the title takes the rain from the sky at the camera, gets the
//! strength of the blend. When they leave the screen, and in a mission or a
//! cutscene, all of it goes back. What the title or a script has written
//! meanwhile stands: each value is put back only over our own. A type with
//! rain of its own, and one that is tagged as dry, keep theirs.
//!
//! The change is in the title's memory only; none of it goes into a save.
//!
//! Ported from PengVIn 868b0c8 (`crates/pengvin-game/src/rain.rs`,
//! GPL-3.0-or-later), which has it from VODKA v0.9.0-rc.4 (GPL-3.0-or-later).
//! That such types can borrow a rainy preset was found by
//! KetcappDev/Larp-Universal-Rain-Fix (ec173d9, MIT); none of its code is here.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::super::{Class, Draft, Hook, Refused, title};
use super::weather_update::{
    self, FORCED, INTERP, NEXT, OVERRIDE, PREV, Seen, TIMED, TIMED_WEIGHT, Types, Use, get, named,
    story_has_the_weather,
};

pub static HOOK: Hook = Hook {
    name: "rain",
    switch: "VICTORY_FIX_RAIN",
    class: Class::Fix,
    what: "the seasons' wet weathers have falling rain",
    plan,
    live: None,
    report: Some(report),
};

/// The override of the falling rain (`f32`, negative: none), and where the
/// title keeps it while a script's lights are on.
const FALLING: usize = 0x9E6_FFD0;
const FALLING_KEPT: usize = 0x9E6_FFE0;

pub(super) const USES: &[Use] = &[
    (
        0x336_E6E0,
        &[0xC5, 0xFB, 0x10, 0x05, 0xE8, 0x18, 0xB0, 0x06],
        FALLING,
    ),
    (
        0x336_E760,
        &[0xC5, 0xFB, 0x10, 0x05, 0x78, 0x18, 0xB0, 0x06],
        FALLING_KEPT,
    ),
];

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    named(d, "falling rain", USES)?;
    weather_update::plan(d)?;
    Ok("wet types borrow the sky of their base type".into())
}

/// Times that rain was lent, the strength now (bits), and the kind that has it.
static LENT: AtomicU64 = AtomicU64::new(0);
static STRENGTH: AtomicU32 = AtomicU32::new(0);
static KIND: AtomicU32 = AtomicU32::new(0);

fn report() -> String {
    let times = LENT.load(Relaxed);
    match f32::from_bits(STRENGTH.load(Relaxed)) {
        s if s > 0.0 => format!(
            "falls at {s:.2} for kind {:#010x}, lent {times} times",
            KIND.load(Relaxed)
        ),
        _ => format!("lends nothing now, lent {times} times"),
    }
}

/// A type's record: its atmosphere's hash with seven more tags behind it, and
/// its preset; and a preset's falling rain.
const ATMOSPHERE: usize = 0x04;
const TAGS: usize = 8;
const PRESET: usize = 0x28;
const PRESET_RAIN: usize = 0x18;

/// The base types with rain.
const DRIZZLE: usize = 7;
const RAIN: usize = 8;
const THUNDERSTORM: usize = 10;
const HURRICANE: usize = 11;
const SHOWER: usize = 12;
const RAINY: [usize; 5] = [DRIZZLE, RAIN, THUNDERSTORM, HURRICANE, SHOWER];

/// The base type of a wet kind, by the hash of the kind's name.
fn base_of_kind(kind: u32) -> Option<usize> {
    Some(match kind {
        0x54A6_9840 => RAIN,
        0x7D71_0BF6 => THUNDERSTORM, // heavy rain
        0xE726_79D5 => SHOWER,
        0x031E_5073 => SHOWER,       // showers
        0xE7CB_5783 => THUNDERSTORM, // heavy shower
        0x995C_7F44 => DRIZZLE,
        0x7C1C_4A13 => THUNDERSTORM,
        0x6515_D1FA => HURRICANE, // tropical storm
        0x320D_0951 => HURRICANE,
        0xB677_829F => RAIN,         // thunder: its base type is dry
        0x606D_FA69 => THUNDERSTORM, // thunder and lightning
        _ => return None,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Falls {
    Nothing,
    Drizzle,
    Rain,
    HeavyRain,
}

/// What a type's tag says of its rain, by the tag's hash, and how much.
const RAIN_TAGS: [(u32, Falls, f32); 16] = [
    (0x03AB_85B6, Falls::Nothing, 0.0),
    (0xCCF4_59BC, Falls::Drizzle, 0.2),
    (0x342D_C4B6, Falls::Drizzle, 0.4),
    (0x2C20_7B4E, Falls::Drizzle, 0.6),
    (0xCE5F_F86F, Falls::Drizzle, 0.8),
    (0x2ADD_2736, Falls::Drizzle, 1.0),
    (0x2F81_3006, Falls::Rain, 0.2),
    (0xDAB7_C79C, Falls::Rain, 0.4),
    (0x7534_96AE, Falls::Rain, 0.6),
    (0x341E_67D4, Falls::Rain, 0.8),
    (0x2045_4440, Falls::Rain, 1.0),
    (0xF959_E7D1, Falls::HeavyRain, 0.2),
    (0xE45B_8E26, Falls::HeavyRain, 0.4),
    (0xF10E_1333, Falls::HeavyRain, 0.6),
    (0x2574_1297, Falls::HeavyRain, 0.8),
    (0x60CE_51BB, Falls::HeavyRain, 1.0),
];

fn falls(tag: u32) -> Option<(Falls, f32)> {
    let found = RAIN_TAGS.iter().find(|(hash, ..)| *hash == tag);
    found.map(|&(_, what, strength)| (what, strength))
}

/// The base type that a wet type borrows from. A shower follows its tag, so
/// that what is seen fits what is heard; a type tagged as dry stays dry.
fn base_of(kind: u32, tag: Option<(Falls, f32)>) -> Option<usize> {
    let base = base_of_kind(kind)?;
    Some(match tag {
        Some((Falls::Nothing, _)) => return None,
        _ if base != SHOWER => base,
        Some((Falls::HeavyRain, s)) if s >= 0.6 => THUNDERSTORM,
        Some((Falls::HeavyRain, _)) => RAIN,
        Some((Falls::Rain, s)) if s >= 0.6 => RAIN,
        Some((Falls::Rain, s)) if s >= 0.4 => DRIZZLE,
        _ => base,
    })
}

/// The weathers on screen. An index of -1 is none.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Blend {
    from: i32,
    to: i32,
    far: f32,
    /// A script's timed change over the other two.
    timed: i32,
    weight: f32,
}

impl Blend {
    fn of_title() -> Blend {
        let alone = [OVERRIDE, FORCED].map(get::<i32>);
        let (from, to, far) = match alone.into_iter().find(|t| *t >= 0) {
            Some(t) => (t, -1, 0.0),
            None => (get(PREV), get(NEXT), get(INTERP)),
        };
        Blend {
            from,
            to,
            far,
            timed: get(TIMED),
            weight: get(TIMED_WEIGHT),
        }
    }
}

fn mix(a: f32, b: f32, share: f32) -> f32 {
    let share = if share.is_finite() {
        share.clamp(0.0, 1.0)
    } else {
        0.0
    };
    a * (1.0 - share) + b * share
}

/// What one type has borrowed: its own preset and atmosphere, and the lent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Loan {
    index: usize,
    kind: u32,
    preset: [usize; 2],
    atmosphere: [u32; 2],
}

/// One for each weather of a [`Blend`].
type Loans = [Option<Loan>; 3];

fn preset_of(types: &Types, index: usize) -> Option<&'static AtomicUsize> {
    let at = types.record(index)? + PRESET;
    // SAFETY: an aligned pointer of the table, which was seen to be writable;
    // it is used within this update only.
    Some(unsafe { AtomicUsize::from_ptr(at as *mut usize) })
}

fn atmosphere_of(types: &Types, index: usize) -> Option<&'static AtomicU32> {
    let at = types.record(index)? + ATMOSPHERE;
    // SAFETY: as above.
    Some(unsafe { AtomicU32::from_ptr(at as *mut u32) })
}

fn tag_of(types: &Types, index: usize) -> Option<(Falls, f32)> {
    let tags = types.record(index)? + ATMOSPHERE;
    (1..TAGS).find_map(|i| {
        // SAFETY: an aligned word of the record.
        falls(unsafe { ((tags + 4 * i) as *const u32).read_volatile() })
    })
}

/// The falling rain of a preset; none if it cannot be read or is no number.
fn rain_of(preset: usize, seen: &mut Seen) -> Option<f32> {
    if preset == 0 {
        return Some(0.0);
    }
    let rain = f32::from_bits(seen.word(preset.checked_add(PRESET_RAIN)?)?);
    rain.is_finite().then(|| rain.max(0.0))
}

impl Loan {
    fn slots(&self, types: &Types) -> Option<(&'static AtomicUsize, &'static AtomicU32)> {
        Some((
            preset_of(types, self.index)?,
            atmosphere_of(types, self.index)?,
        ))
    }

    /// Both values are there afterwards, or neither.
    fn give(&self, types: &Types) -> bool {
        let Some((preset, atmosphere)) = self.slots(types) else {
            return false;
        };
        let there = preset.load(Relaxed);
        let [own, lent] = self.preset;
        if there != lent
            && preset
                .compare_exchange(own, lent, Relaxed, Relaxed)
                .is_err()
        {
            return false;
        }
        let [own, lent] = self.atmosphere;
        if atmosphere.load(Relaxed) != lent
            && atmosphere
                .compare_exchange(own, lent, Relaxed, Relaxed)
                .is_err()
        {
            preset.store(there, Relaxed);
            return false;
        }
        true
    }

    /// Puts back what is still ours.
    fn end(&self, types: &Types, seen: &mut Seen) {
        // Another table in the same place: nothing of it is ours.
        if types.kind(self.index, seen) != Some(self.kind) {
            return;
        }
        let Some((preset, atmosphere)) = self.slots(types) else {
            return;
        };
        let there = preset.load(Relaxed);
        let [own, lent] = self.preset;
        if there == lent && rain_of(own, seen).is_some() {
            let _ = preset.compare_exchange(lent, own, Relaxed, Relaxed);
        }
        if self.preset.contains(&there) {
            let [own, lent] = self.atmosphere;
            let _ = atmosphere.compare_exchange(lent, own, Relaxed, Relaxed);
        }
    }
}

/// The rain of one type, and the loan that it takes. `None`: something is not
/// as it should be, and nothing is lent at all.
fn rain_and_loan(
    types: &Types,
    index: i32,
    old: &Loans,
    seen: &mut Seen,
) -> Option<(f32, Option<Loan>)> {
    let index = usize::try_from(index).ok()?;
    let there = preset_of(types, index)?.load(Relaxed);
    let atmosphere = atmosphere_of(types, index)?.load(Relaxed);
    let kind = types.kind(index, seen)?;
    let tag = tag_of(types, index);
    let Some(base) = base_of(kind, tag) else {
        return Some((rain_of(there, seen)?, None));
    };
    // What is there may be lent already, or half of it, if the title has put
    // back the preset alone.
    let ours = old.iter().flatten().find(|l| {
        l.index == index
            && l.kind == kind
            && (there == l.preset[1] || (there == l.preset[0] && atmosphere == l.atmosphere[1]))
    });
    let own = ours.map_or((there, atmosphere), |l| (l.preset[0], l.atmosphere[0]));
    let rain = rain_of(own.0, seen)?;
    if rain > 0.0 {
        return Some((rain, None));
    }
    let lent = preset_of(types, base)?.load(Relaxed);
    let borrowed = rain_of(lent, seen)?;
    if borrowed <= 0.0 {
        return None;
    }
    let loan = Loan {
        index,
        kind,
        preset: [own.0, lent],
        atmosphere: [own.1, atmosphere_of(types, base)?.load(Relaxed)],
    };
    Some((tag.map_or(borrowed, |(_, s)| borrowed.max(s)), Some(loan)))
}

/// The loans for a blend and its strength; none if it needs no loan.
fn wanted(types: &Types, b: Blend, old: &Loans, seen: &mut Seen) -> Option<(Loans, f32)> {
    let (from, first) = rain_and_loan(types, b.from, old, seen)?;
    let (to, second) = if b.to == -1 || b.to == b.from {
        (from, None)
    } else {
        rain_and_loan(types, b.to, old, seen)?
    };
    let (timed, third) = if b.timed == -1 || b.timed == b.from {
        (from, None)
    } else if b.timed == b.to {
        (to, None)
    } else {
        rain_and_loan(types, b.timed, old, seen)?
    };
    let mut strength = mix(from, to, b.far);
    if b.timed != -1 {
        strength = mix(strength, timed, b.weight);
    }
    let loans = [first, second, third];
    if strength <= 0.0 || loans == [None; 3] {
        return None;
    }
    // Before a new loan: a table whose base types are dry is not the one that
    // this was written for.
    if loans != *old {
        for base in RAINY {
            if rain_of(preset_of(types, base)?.load(Relaxed), seen)? <= 0.0 {
                return None;
            }
        }
    }
    Some((loans, strength.min(1.0)))
}

/// What is lent now.
struct Lent {
    /// The table that the loans are in.
    table: usize,
    loans: Loans,
    /// The override as it was, and ours (bits).
    falling: Option<[u32; 2]>,
}

impl Lent {
    const fn new() -> Lent {
        Lent {
            table: 0,
            loans: [None; 3],
            falling: None,
        }
    }

    fn end_falling(&mut self, falling: &AtomicU32) {
        if let Some([own, mine]) = self.falling.take() {
            let _ = falling.compare_exchange(mine, own, Relaxed, Relaxed);
        }
    }

    fn end_all(&mut self, types: &Types, falling: &AtomicU32, seen: &mut Seen) {
        for loan in self.loans.iter().flatten() {
            loan.end(types, seen);
        }
        self.loans = [None; 3];
        self.end_falling(falling);
    }

    /// Brings the loans and the override to what `blend` needs; none ends all.
    fn update(
        &mut self,
        types: Option<Types>,
        blend: Option<Blend>,
        falling: &AtomicU32,
        seen: &mut Seen,
    ) {
        let Some(types) = types else {
            // Not to be reached now. The loans are looked at again when it is.
            self.end_falling(falling);
            return;
        };
        if self.table != types.table {
            // The loans went with the old one.
            self.end_falling(falling);
            self.loans = [None; 3];
            self.table = types.table;
        }
        let Some((loans, strength)) = blend.and_then(|b| wanted(&types, b, &self.loans, seen))
        else {
            self.end_all(&types, falling, seen);
            return;
        };
        for old in self.loans.iter().flatten() {
            if !loans.contains(&Some(*old)) {
                old.end(&types, seen);
            }
        }
        if loans != self.loans {
            LENT.fetch_add(1, Relaxed);
        }
        self.loans = loans;
        if !loans.iter().flatten().all(|l| l.give(&types)) {
            self.end_all(&types, falling, seen);
            return;
        }
        let there = falling.load(Relaxed);
        let own = match self.falling {
            Some([own, mine]) if mine == there => own,
            // The title's or a script's own: only "none" makes way.
            _ if f32::from_bits(there) < 0.0 && f32::from_bits(there).is_finite() => there,
            _ => {
                self.falling = None;
                return;
            }
        };
        let mine = strength.to_bits();
        let written = falling.compare_exchange(there, mine, Relaxed, Relaxed);
        self.falling = written.is_ok().then_some([own, mine]);
    }
}

static STATE: Mutex<(Lent, Seen)> = Mutex::new((Lent::new(), Seen::new()));

/// After the title's update, on its thread.
pub(super) fn after() {
    // The update has one thread; a second would find this taken.
    let Ok(mut state) = STATE.try_lock() else {
        return;
    };
    let (lent, seen) = &mut *state;
    seen.roots();
    let types = Types::of_title(seen);
    let blend = (!story_has_the_weather(seen)).then(Blend::of_title);
    // SAFETY: two aligned words of the title's data.
    let [falling, kept] =
        [FALLING, FALLING_KEPT].map(|at| unsafe { AtomicU32::from_ptr(title(at) as *mut u32) });
    // A script's lights that go off must not bring our rain back.
    if let Some([own, mine]) = lent.falling {
        let _ = kept.compare_exchange(mine, own, Relaxed, Relaxed);
    }
    lent.update(types, blend, falling, seen);
    let strength = lent.falling.map_or(0, |[_, mine]| mine);
    STRENGTH.store(strength, Relaxed);
    if let Some(loan) = lent.loans.iter().flatten().next() {
        KIND.store(loan.kind, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn showers_follow_their_tag_and_dry_types_stay_dry() {
        const SHOWERS: u32 = 0x031E_5073;
        let tagged = |kind, tag| base_of(kind, falls(tag));
        assert_eq!(tagged(SHOWERS, 0), Some(SHOWER));
        assert_eq!(tagged(SHOWERS, 0x60CE_51BB), Some(THUNDERSTORM));
        assert_eq!(tagged(SHOWERS, 0xE45B_8E26), Some(RAIN));
        assert_eq!(tagged(SHOWERS, 0x2045_4440), Some(RAIN));
        assert_eq!(tagged(SHOWERS, 0xDAB7_C79C), Some(DRIZZLE));
        assert_eq!(tagged(SHOWERS, 0x2F81_3006), Some(SHOWER));
        assert_eq!(tagged(SHOWERS, 0x03AB_85B6), None);
        // Dry thunder; a kind that is not wet.
        assert_eq!(tagged(0xB677_829F, 0x03AB_85B6), None);
        assert_eq!(tagged(0xB677_829F, 0), Some(RAIN));
        assert_eq!(tagged(0x614A_1F91, 0x60CE_51BB), None);
    }

    #[test]
    fn a_blend_that_is_no_number_is_its_start() {
        assert_eq!(mix(0.25, 0.75, f32::NAN), 0.25);
        assert_eq!(mix(0.25, 0.75, 2.0), 0.75);
        assert_eq!(mix(0.25, 0.75, 0.5), 0.5);
    }

    /// The loans on a table made here; Windows says what memory there is.
    #[cfg(windows)]
    mod on_a_table {
        use super::*;

        const COUNT: usize = 20;
        const DRY: i32 = 17;
        /// Wet by its kind, with a preset without rain.
        const WET: i32 = 18;
        /// Wet, with rain of its own.
        const RAINING: i32 = 19;
        const OWN_RAIN: f32 = 0.25;
        const BASE_RAIN: f32 = 0.75;
        const NONE: f32 = -1.0;

        /// Where the presets and the kind's name lie, in bytes.
        const PRESETS: usize = 0x1000;
        const NAME: usize = 0x1800;

        struct Table {
            base: usize,
            falling: AtomicU32,
            lent: Lent,
            seen: Seen,
        }

        impl Table {
            fn new() -> Table {
                // Never freed: the updates write to it by its address.
                let memory = Box::leak(vec![0u64; 0x400].into_boxed_slice());
                let mut t = Table {
                    base: memory.as_mut_ptr().expose_provenance(),
                    falling: AtomicU32::new(NONE.to_bits()),
                    lent: Lent::new(),
                    seen: Seen::new(),
                };
                for (i, rain) in [0.0, OWN_RAIN, BASE_RAIN].into_iter().enumerate() {
                    t.put(t.preset_at(i) + PRESET_RAIN, f32::to_bits(rain));
                }
                t.put(t.base + NAME, 0x54A6_9840u32);
                for index in RAINY {
                    t.record(index as i32, 0xAA00 + index as u32, 2, true);
                }
                t.record(DRY, 0x33, 0, false);
                t.record(WET, 0x11, 0, true);
                t.record(RAINING, 0x55, 1, true);
                t
            }

            fn preset_at(&self, i: usize) -> usize {
                self.base + PRESETS + 0x80 * i
            }

            fn put<T>(&self, at: usize, v: T) {
                // SAFETY: aligned and inside the leaked memory.
                unsafe { (at as *mut T).write(v) }
            }

            fn record(&mut self, index: i32, atmosphere: u32, preset: usize, wet: bool) {
                let at = self.base + index as usize * Types::STRIDE;
                self.put(at + ATMOSPHERE, atmosphere);
                self.put(at + PRESET, self.preset_at(preset));
                let name = if wet { self.base + NAME } else { 0 };
                self.put(at + Types::KIND, name);
            }

            fn types(&mut self) -> Types {
                Types::at(self.base, COUNT, &mut self.seen).unwrap()
            }

            /// The override after an update.
            fn update(&mut self, blend: Option<Blend>) -> f32 {
                let types = self.types();
                self.lent
                    .update(Some(types), blend, &self.falling, &mut self.seen);
                f32::from_bits(self.falling.load(Relaxed))
            }

            /// The number of its preset, and its atmosphere.
            fn now(&mut self, index: i32) -> (usize, u32) {
                let types = self.types();
                let preset = preset_of(&types, index as usize).unwrap().load(Relaxed);
                let atmosphere = atmosphere_of(&types, index as usize).unwrap();
                (
                    (preset - self.preset_at(0)) / 0x80,
                    atmosphere.load(Relaxed),
                )
            }
        }

        fn blend(from: i32, to: i32, far: f32) -> Option<Blend> {
            Some(Blend {
                from,
                to,
                far,
                timed: -1,
                weight: 0.0,
            })
        }

        const OWN: (usize, u32) = (0, 0x11);
        const BORROWED: (usize, u32) = (2, 0xAA08);

        #[test]
        fn a_wet_type_borrows_and_gives_back() {
            let mut t = Table::new();
            assert_eq!(t.update(blend(WET, -1, 0.0)), BASE_RAIN);
            assert_eq!(t.now(WET), BORROWED);
            // Again: the same loan, not one of a loan.
            assert_eq!(t.update(blend(WET, -1, 0.0)), BASE_RAIN);
            assert_eq!(t.lent.loans[0].unwrap().atmosphere, [0x11, 0xAA08]);
            // A mission, or a dry type.
            for end in [None, blend(DRY, -1, 0.0)] {
                assert_eq!(t.update(end), NONE);
                assert_eq!(t.now(WET), OWN);
                assert_eq!(t.update(blend(WET, -1, 0.0)), BASE_RAIN);
            }
        }

        #[test]
        fn the_strength_follows_the_blend() {
            let mut t = Table::new();
            assert_eq!(t.update(blend(DRY, WET, 0.5)), BASE_RAIN / 2.0);
            // Not there yet: nothing falls.
            assert_eq!(t.update(blend(DRY, WET, 0.0)), NONE);
            assert_eq!(t.update(blend(WET, RAINING, 0.5)), 0.5);
            assert_eq!(t.now(RAINING), (1, 0x55));
            // A script's change on top.
            let timed = Blend {
                timed: WET,
                weight: 0.5,
                ..blend(DRY, -1, 0.0).unwrap()
            };
            assert_eq!(t.update(Some(timed)), BASE_RAIN / 2.0);
            assert_eq!(t.now(WET), BORROWED);
        }

        #[test]
        fn what_needs_no_loan_is_the_titles() {
            let mut t = Table::new();
            for b in [blend(DRY, -1, 0.0), blend(RAINING, DRY, 0.5)] {
                assert_eq!(t.update(b), NONE);
            }
            // Indexes that no type has.
            for b in [blend(-1, -1, 0.0), blend(COUNT as i32, WET, 0.5)] {
                assert_eq!(t.update(b), NONE);
                assert_eq!(t.now(WET), OWN);
            }
        }

        #[test]
        fn what_others_write_stands() {
            let mut t = Table::new();
            // A script sets the falling rain: it stays, also at the end.
            t.update(blend(WET, -1, 0.0));
            t.falling.store(0.1f32.to_bits(), Relaxed);
            assert_eq!(t.update(blend(WET, -1, 0.0)), 0.1);
            assert_eq!(t.update(None), 0.1);
            assert_eq!(t.now(WET), OWN);
            // The title puts back the preset alone: lent again, and what was
            // first there comes back.
            t.falling.store(NONE.to_bits(), Relaxed);
            t.update(blend(WET, -1, 0.0));
            let (types, own) = (t.types(), t.preset_at(0));
            preset_of(&types, WET as usize).unwrap().store(own, Relaxed);
            assert_eq!(t.update(blend(WET, -1, 0.0)), BASE_RAIN);
            assert_eq!(t.now(WET), BORROWED);
            assert_eq!(t.update(None), NONE);
            assert_eq!(t.now(WET), OWN);
        }

        #[test]
        fn a_table_with_dry_base_types_lends_nothing() {
            let mut t = Table::new();
            t.record(HURRICANE as i32, 0, 0, true);
            assert_eq!(t.update(blend(WET, -1, 0.0)), NONE);
            assert_eq!(t.now(WET), OWN);
        }

        #[test]
        fn a_table_out_of_reach_ends_the_rain() {
            let mut t = Table::new();
            t.update(blend(WET, -1, 0.0));
            t.lent
                .update(None, blend(WET, -1, 0.0), &t.falling, &mut t.seen);
            assert_eq!(f32::from_bits(t.falling.load(Relaxed)), NONE);
            // Back: the loan is known and ends as ever.
            assert_eq!(t.update(None), NONE);
            assert_eq!(t.now(WET), OWN);
        }
    }
}
