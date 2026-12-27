//! A forced weather that does not let go.
//!
//! The title draws each day's weather from the schedule of a season, and
//! scripts force a type over it. The way back to the schedule has faults of
//! the title's own, on a console too, so that one weather can stay for days of
//! the game, or for good. The schedule is read at the clock *shifted* by two
//! offsets, whole days and a part of a day.
//!
//! In place:
//!
//! - **The hold after a release.** Its end is worked out from the clock as it
//!   is and compared with the shifted one: it ends days late, or at once. Its
//!   end is now taken from the shifted clock, and the looks ahead that go with
//!   it count the part of a day.
//! - **The day before the first.** `(day - 1) % days`, unsigned, is another
//!   day than the last one. It is `(day + days - 1) % days` now.
//! - **A clear during a timed change.** The script's "clear" does nothing while
//!   no type is forced, yet a change under way will force its type at its end.
//!   The change is now told not to.
//! - **A hold that is over while a type is forced.** The title ends it only on
//!   the way that a forced type skips. [`before`] ends it, by the title's test.
//!
//! And [`after`] looks for **a lock that a script left behind**, which the
//! title never does, and gives it back in the way of the script's own "clear".
//! It keeps off whatever somebody may still want ([`Watch`]):
//!
//! - nothing while a mission is on, or an atmosphere of a mission or cutscene;
//! - nothing while a timed change, a script's blend, a hold or the override is
//!   under way, or in a set of days that is not one of the four seasons;
//! - only types of ordinary kinds ([`ORDINARY`]). A hurricane, a tropical
//!   storm, hail, a sandstorm and every kind not known here are the story's,
//!   also between two missions, and stay for as long as the story leaves them;
//! - after [`LEFT_BY_MISSION`] for a lock from a mission that has ended, else
//!   after [`LEFT_ALONE`], both of play with a running clock;
//! - a lock that is back right after its release has a script behind it that
//!   still runs, and is not touched again.
//!
//! What this fix does **not** do, though others do: set the season by the
//! story's progress. That is [`super::season`], with a switch of its own.
//!
//! The title guards this data by two locks. Its own weather code (what the
//! timelines of cutscenes run) takes [`WEATHER_LOCK`], the scripts' commands
//! take [`SCRIPT_LOCK`]. A release takes both, without waiting: if one is
//! busy, the next frame tries again. (The first ports of the watch took only
//! the scripts'; Tequila be81e62 found the weather's.) That the clock runs is
//! seen from the clock. The byte at `0x7F028B3`, which those ports read as "the
//! clock is paused", says that a cheat was used (Tequila's issue 108).
//!
//! Ported from PengVIn 868b0c8 (`crates/pengvin-game/src/weather.rs`), whose
//! offsets are from sov87/larp-weather-fix 4a675df (`rust/weather.rs`); the
//! watch follows Tequila be81e62 and 207a096 (`weather.rs`), the way to take a
//! lock without waiting LarpCity's larp 507b0b8b (`weather/rain.rs`). All are
//! GPL-3.0-or-later. Left out of PengVIn's: the blend's limit on speed and the
//! countdown on a camera's cut, which hold nothing back.

use std::sync::Mutex;
use std::sync::atomic::{
    AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed},
};
use std::time::{Duration, Instant};

use super::super::{Class, Draft, Hook, Refused, title};
use super::weather_update::{
    self, FORCED, NEXT, OVERRIDE, PREV, Seen, TIMED, Types, Use, get, named, story_has_the_weather,
};

pub static HOOK: Hook = Hook {
    name: "weather",
    switch: "VICTORY_FIX_WEATHER",
    class: Class::Fix,
    what: "a forced weather goes back to the schedule",
    plan,
    live: None,
    report: Some(report),
};

/// The clock: eight words, a [`Date`].
pub(super) const CLOCK: usize = 0xAB5_CDC0;
/// The offsets of the schedule: days, and a part of a day (`f32`).
const DAY_OFFSET: usize = 0xAB4_6140;
const TIME_OFFSET: usize = 0xAB4_6144;
/// The end of a hold in seconds since 1970 by the shifted clock (0: none).
pub(super) const HOLD_UNTIL: usize = 0xAB4_61C8;
/// A byte: a script has frozen the weather.
pub(super) const FROZEN: usize = 0xAB4_61D0;
/// The type that a script's blend comes from (-1: none).
pub(super) const BLEND_FROM: usize = 0xAB4_61E8;
/// The set of days in use: 0 to 3 are the seasons. Then the half of it.
pub(super) const SEASON: usize = 0xAB4_6548;
const SEASONS: u32 = 4;
pub(super) const WEATHER_LOCK: usize = 0xAB4_5E60;
pub(super) const SCRIPT_LOCK: usize = 0xAAD_44E0;

/// `is_over(clock) -> bool`: whether the hold's end is past.
const IS_OVER: usize = 0x237_10A0;
/// `add(date, days)`, `add(date, seconds)`, `set(date, day, month, year)`.
const ADD_DAYS: usize = 0x51A_D0A0;
const ADD_SECONDS: usize = 0x51A_CFB0;
const SET_DATE: usize = 0x51A_CD40;
/// `at(out, time) -> out`: today by the clock, at that time.
const TODAY_AT: usize = 0x301_36A0;
/// `between(a, b) -> i32`: seconds from `a` to `b`.
const BETWEEN: usize = 0x51A_CF50;
/// `look(hours, day out, weather out)`: the schedule, hours from now.
const LOOK: usize = 0x158_1280;
/// `hand_back(type, may pick another)`: what the script's "clear" runs.
const HAND_BACK: usize = 0x237_0C10;
/// `freeze(on)`.
const FREEZE: usize = 0x237_21A0;
const UNLOCK: usize = 0x4D9_DAB0;

/// The calls that go to our functions: of the look at the schedule when a type
/// is handed back; and in the release, of the two looks ahead and of the
/// hold's end and its place before or after now.
const NOW: (usize, [u8; 5]) = (0x237_0E5A, [0xE8, 0x21, 0x04, 0x21, 0xFF]);
const AHEAD: [(usize, [u8; 5]); 2] = [
    (0x237_1C86, [0xE8, 0x25, 0xB3, 0xE3, 0x02]),
    (0x237_1CEB, [0xE8, 0xC0, 0xB2, 0xE3, 0x02]),
];
const END: (usize, [u8; 5]) = (0x237_1DF3, [0xE8, 0xA8, 0x18, 0xCA, 0x00]);
const FROM_NOW: (usize, [u8; 5]) = (0x237_1E02, [0xE8, 0x49, 0xB1, 0xE3, 0x02]);

pub(super) const USES: &[Use] = &[
    (
        0x237_0F62,
        &[0x80, 0x3D, 0x67, 0x52, 0x7D, 0x08, 0x00],
        FROZEN,
    ),
    (
        0x237_10DF,
        &[0x8B, 0x35, 0xE3, 0x50, 0x7D, 0x08],
        HOLD_UNTIL,
    ),
    (
        0x237_0976,
        &[0x8B, 0x05, 0x6C, 0x58, 0x7D, 0x08],
        BLEND_FROM,
    ),
    (
        0x237_1038,
        &[0xC5, 0xFC, 0x10, 0x05, 0x80, 0xBD, 0x7E, 0x08],
        CLOCK,
    ),
    (
        0x237_10A9,
        &[0x8B, 0x15, 0x91, 0x50, 0x7D, 0x08],
        DAY_OFFSET,
    ),
    (
        0x237_10C3,
        &[0xC5, 0xFA, 0x10, 0x05, 0x79, 0x50, 0x7D, 0x08],
        TIME_OFFSET,
    ),
    (0x237_0FA8, &[0x8B, 0x05, 0x9A, 0x55, 0x7D, 0x08], SEASON),
    (0x237_104C, &[0xE8, 0x4F, 0x00, 0x00, 0x00], IS_OVER),
    (0x237_10BE, &[0xE8, 0xDD, 0xBF, 0xE3, 0x02], ADD_DAYS),
    (0x237_10DA, &[0xE8, 0xD1, 0xBE, 0xE3, 0x02], ADD_SECONDS),
    (0x301_3694, &[0xE9, 0xA7, 0x96, 0x19, 0x02], SET_DATE),
    (0x237_0A3B, &[0xE8, 0xD0, 0x01, 0x00, 0x00], HAND_BACK),
    (0x334_69DB, &[0xE8, 0xC0, 0xB7, 0x02, 0xFF], FREEZE),
    // The title's weather code takes its lock and gives it back; a script's
    // command takes the scripts'.
    (
        0x4C3_9E9E,
        &[0x48, 0x8D, 0x0D, 0xBB, 0xBF, 0xF0, 0x05],
        WEATHER_LOCK,
    ),
    (0x4C3_9F1D, &[0xE9, 0x8E, 0x3B, 0x16, 0x00], UNLOCK),
    (
        0x3E9_20DF,
        &[0x48, 0x8D, 0x3D, 0xFA, 0x23, 0xC4, 0x06],
        SCRIPT_LOCK,
    ),
    (NOW.0, &NOW.1, LOOK),
    (AHEAD[0].0, &AHEAD[0].1, ADD_SECONDS),
    (AHEAD[1].0, &AHEAD[1].1, ADD_SECONDS),
    (END.0, &END.1, TODAY_AT),
    (FROM_NOW.0, &FROM_NOW.1, BETWEEN),
];

/// How the title's lock is taken: it reads the thread's number, the word of a
/// free lock becomes the number and one holder, and the count beside it is 1.
const LOCK_CODE: [(usize, &[u8]); 4] = [
    (0x4B61, &[0x8B, 0xB8, 0x54, 0x14, 0x00, 0x00]), // mov edi, [rax+1454h]
    (
        0x4B80,
        &[
            0x49, 0x89, 0xFF, // mov r15, rdi
            0x49, 0xC1, 0xE7, 0x20, // shl r15, 20h
            0x49, 0xFF, 0xC7, // inc r15
        ],
    ),
    (
        0x4B8E,
        &[
            0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, // mov r14, free
            0x4C, 0x89, 0xF0, // mov rax, r14
            0xF0, 0x4C, 0x0F, 0xB1, 0x3E, // lock cmpxchg [rsi], r15
        ],
    ),
    (0x4BDF, &[0xC7, 0x46, 0x10, 0x01, 0x00, 0x00, 0x00]), // mov [rsi+10h], 1
];

/// The day before, up to the function's end and two bytes of its padding.
const DAY_BEFORE: usize = 0x237_0F28;
const DAY_BEFORE_CODE: [u8; 28] = [
    0xFF, 0xC8, // dec eax
    0x31, 0xD2, // xor edx, edx
    0xF7, 0xF1, // div ecx
    0x41, 0x8B, 0x04, 0x91, // mov eax, [r9+rdx*4]
    0x48, 0x8D, 0x04, 0x80, // lea rax, [rax+rax*4]
    0x48, 0xC1, 0xE0, 0x04, // shl rax, 4
    0x48, 0x03, 0x05, 0xE7, 0x55, 0x7D, 0x08, // add rax, [rip+patterns]
    0xC3, 0xCC, 0xCC, // ret
];
const DAY_BEFORE_NEW: [u8; 28] = [
    0x8D, 0x44, 0x08, 0xFF, // lea eax, [rax+rcx-1]
    0x31, 0xD2, // xor edx, edx
    0xF7, 0xF1, // div ecx
    0x41, 0x8B, 0x04, 0x91, // mov eax, [r9+rdx*4]
    0x48, 0x8D, 0x04, 0x80, // lea rax, [rax+rax*4]
    0x48, 0xC1, 0xE0, 0x04, // shl rax, 4
    0x48, 0x03, 0x05, 0xE5, 0x55, 0x7D, 0x08, // add rax, [rip+patterns]
    0xC3, // ret
];

/// The script's "clear" after its read of the forced type, up to the
/// function's end and seven bytes of its padding.
const CLEAR: usize = 0x3EB_8516;
const CLEAR_CODE: [u8; 19] = [
    0x85, 0xC9, // test ecx, ecx
    0x78, 0x07, // js out
    0xB2, 0x01, // mov dl, 1
    0xE9, 0xEF, 0x86, 0x4B, 0xFE, // jmp hand_back
    0xC3, // out: ret
    0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC, 0xCC,
];
const CLEAR_NEW: [u8; 19] = [
    0x85, 0xC9, // test ecx, ecx
    0x79, 0x08, // jns back
    0xC6, 0x05, 0xA4, 0xDC, 0xC8, 0x06, 0x00, // mov byte [rip+stay], 0
    0xC3, // ret
    0xB2, 0x01, // back: mov dl, 1
    0xE9, 0xE7, 0x86, 0x4B, 0xFE, // jmp hand_back
];

/// Compares what [`super::season`] uses of this too.
pub(super) fn relies_on(d: &Draft) -> Result<(), Refused> {
    named(d, "forced weather's data", USES)?;
    LOCK_CODE
        .iter()
        .try_for_each(|(at, code)| d.relies_on("title's lock", *at, code))
}

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    relies_on(d)?;
    d.code(
        "weather's day before",
        DAY_BEFORE,
        &DAY_BEFORE_CODE,
        &DAY_BEFORE_NEW,
    )?;
    d.code("weather's clear", CLEAR, &CLEAR_CODE, &CLEAR_NEW)?;
    let f = look as *const () as usize;
    d.retarget("weather's look at now", NOW.0, NOW.1, f)?;
    for (at, code) in AHEAD {
        let f = ahead as *const () as usize;
        d.retarget("weather's look ahead", at, code, f)?;
    }
    let f = end_of_hold as *const () as usize;
    d.retarget("weather's hold", END.0, END.1, f)?;
    let f = from_now as *const () as usize;
    d.retarget("weather's hold from now", FROM_NOW.0, FROM_NOW.1, f)?;
    weather_update::plan(d)?;
    Ok("holds end on time, and locks left behind are let go".into())
}

/// Holds ended, locks let go after a mission and without one, and tries that
/// found a lock of the title's busy.
static DONE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn report() -> String {
    let n = |i: usize| DONE[i].load(Relaxed);
    format!(
        "{} holds ended under a forced type, locks let go: {} left by a mission, {} left alone ({} tries at a busy lock)",
        n(0),
        n(1),
        n(2),
        n(3)
    )
}

/// The title's date: weekday, day, month, year, hour, minute, second, ms.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Date(pub [i32; 8]);

/// The title's function at `at`, as `$f`.
macro_rules! title_fn {
    ($at:expr => $f:ty) => {
        // SAFETY: planning compared a call of the title's to this function,
        // and `$f` is how that call uses it.
        unsafe { std::mem::transmute::<usize, $f>(title($at)) }
    };
}
pub(super) use title_fn;

/// The schedule's part of a day in seconds, rounded as the title does it.
fn offset_seconds() -> i32 {
    (get::<f32>(TIME_OFFSET) * 86_400.0) as i32
}

/// The clock as the schedule and the hold's test see it.
fn shifted_clock() -> Date {
    let mut now: Date = get(CLOCK);
    title_fn!(ADD_DAYS => extern "win64" fn(*mut Date, i32) -> u64)(&mut now, get(DAY_OFFSET));
    title_fn!(ADD_SECONDS => extern "win64" fn(*mut Date, i32) -> u64)(&mut now, offset_seconds());
    now
}

/// For [`LOOK`]: with the part of a day, which the title's call leaves out.
extern "win64" fn look(hours: f32, day: usize, out: usize) -> u64 {
    let hours = hours + get::<f32>(TIME_OFFSET) * 24.0;
    title_fn!(LOOK => extern "win64" fn(f32, usize, usize) -> u64)(hours, day, out)
}

/// For [`ADD_SECONDS`] on the clock: likewise. (The days are added by what
/// reads the result.)
extern "win64" fn ahead(date: *mut Date, seconds: i32) -> u64 {
    let seconds = seconds.wrapping_add(offset_seconds());
    title_fn!(ADD_SECONDS => extern "win64" fn(*mut Date, i32) -> u64)(date, seconds)
}

/// For [`TODAY_AT`]: the day is that of the shifted clock.
extern "win64" fn end_of_hold(out: *mut Date, time: usize) -> *mut Date {
    let out = title_fn!(TODAY_AT => extern "win64" fn(*mut Date, usize) -> *mut Date)(out, time);
    let Date([_, day, month, year, ..]) = shifted_clock();
    title_fn!(SET_DATE => extern "win64" fn(*mut Date, i32, i32, i32) -> u64)(
        out, day, month, year,
    );
    out
}

/// For [`BETWEEN`] the clock and the hold's end: from the shifted clock.
extern "win64" fn from_now(_: *const Date, end: *const Date) -> i32 {
    title_fn!(BETWEEN => extern "win64" fn(*const Date, *const Date) -> i32)(&shifted_clock(), end)
}

/// Before the title's update: ends a hold that is over, where the title will
/// not come to it.
pub(super) fn before() {
    let skipped = get::<i32>(FORCED) >= 0 || get::<u8>(FROZEN) != 0;
    if !skipped || get::<i32>(HOLD_UNTIL) <= 0 {
        return;
    }
    let clock: Date = get(CLOCK);
    if title_fn!(IS_OVER => extern "win64" fn(*const Date) -> u8)(&clock) != 0 {
        // SAFETY: what the title does then, on the same thread.
        unsafe { (title(HOLD_UNTIL) as *mut i32).write_volatile(0) };
        DONE[0].fetch_add(1, Relaxed);
    }
}

/// Kinds of weather that come and go by themselves, by the hash of the name.
const ORDINARY: [u32; 19] = [
    0xF5A8_7B65, // high pressure
    0x614A_1F91, // sunny
    0x36A8_3D84, // clear
    0x5974_E8E5, // misty
    0xD61B_DE01, // fog
    0x30FD_AF5C, // clouds
    0xBB89_8D2D, // overcast
    0x19D4_F1D9, // dark overcast
    0x27C5_E0D7, // dark overcast, the base type
    0xCD48_9A71, // light overcast
    0x995C_7F44, // drizzle
    0xE726_79D5, // shower
    0x031E_5073, // showers
    0xE7CB_5783, // heavy shower
    0x54A6_9840, // rain
    0x7D71_0BF6, // heavy rain
    0xB677_829F, // thunder
    0x606D_FA69, // thunder and lightning
    0x7C1C_4A13, // thunderstorm
];

/// How long a lock may stay once the mission that had it is over, and one that
/// came without a mission.
const LEFT_BY_MISSION: Duration = Duration::from_secs(120);
const LEFT_ALONE: Duration = Duration::from_secs(600);
/// A lock that is back this soon has a script that still runs.
const BACK: Duration = Duration::from_secs(10);
/// The clock runs if its second has changed within this.
const RUNS: Duration = Duration::from_secs(5);
/// The most that one frame counts for: a load is no play.
const FRAME: Duration = Duration::from_millis(250);

/// What a script holds the weather with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    /// The forced type, -1 for none.
    forced: i32,
    frozen: bool,
}

impl Held {
    const NOT: Held = Held {
        forced: -1,
        frozen: false,
    };
}

/// One look at the weather.
#[derive(Clone, Copy, Debug)]
struct Look {
    held: Held,
    /// A mission, a cutscene or a special set of days has the weather.
    owned: bool,
    /// A change, a blend or a hold is under way.
    changing: bool,
    /// All types that the lock keeps up are of an ordinary kind.
    ordinary: bool,
    /// The clock's second.
    second: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Left {
    ByMission,
    Alone,
}

/// How long a lock has stood, and whether anybody may still want it.
struct Watch {
    held: Held,
    /// It was there in a mission.
    from_mission: bool,
    stood: Duration,
    looked: Option<Instant>,
    second: i32,
    ticked: Option<Instant>,
    /// The lock let go last, and when it was last seen to go.
    let_go: Option<(Held, Instant)>,
    /// Let go once and back at once: left alone.
    kept: bool,
}

impl Watch {
    const fn new() -> Watch {
        Watch {
            held: Held::NOT,
            from_mission: false,
            stood: Duration::ZERO,
            looked: None,
            second: -1,
            ticked: None,
            let_go: None,
            kept: false,
        }
    }

    /// Takes a look in. An answer means that the lock is to be let go; it
    /// comes with every look until [`Watch::gone`] or a change.
    fn look(&mut self, now: Instant, l: Look) -> Option<Left> {
        let frame = self
            .looked
            .map_or(Duration::ZERO, |t| now.saturating_duration_since(t))
            .min(FRAME);
        self.looked = Some(now);
        if l.second != self.second {
            // The first look only learns where the clock is.
            if self.second >= 0 {
                self.ticked = Some(now);
            }
            self.second = l.second;
        }
        if l.changing {
            // Also our own way back, which may take most of a minute.
            self.stood = Duration::ZERO;
            if let Some((_, at)) = &mut self.let_go {
                *at = now;
            }
            return None;
        }
        if l.held != self.held {
            if self.kept {
                // A script that sets it again and again may leave a gap.
                self.let_go = Some((self.held, now));
            }
            self.kept = self
                .let_go
                .is_some_and(|(h, at)| h == l.held && now.saturating_duration_since(at) < BACK);
            self.held = l.held;
            self.from_mission = false;
            self.stood = Duration::ZERO;
        }
        if l.held == Held::NOT {
            return None;
        }
        if l.owned {
            self.from_mission = true;
        }
        if l.owned || !l.ordinary || self.kept {
            self.stood = Duration::ZERO;
            return None;
        }
        let runs = |t: Instant| now.saturating_duration_since(t) < RUNS;
        if !self.ticked.is_some_and(runs) {
            return None;
        }
        self.stood += frame;
        let (limit, left) = match self.from_mission {
            true => (LEFT_BY_MISSION, Left::ByMission),
            false => (LEFT_ALONE, Left::Alone),
        };
        (self.stood >= limit).then_some(left)
    }

    /// The lock was let go.
    fn gone(&mut self, now: Instant) {
        self.let_go = Some((self.held, now));
        self.held = Held::NOT;
        self.stood = Duration::ZERO;
    }
}

static WATCH: Mutex<(Watch, Seen)> = Mutex::new((Watch::new(), Seen::new()));

fn held() -> Held {
    Held {
        forced: get::<i32>(FORCED).max(-1),
        frozen: get::<u8>(FROZEN) != 0,
    }
}

fn look_now(seen: &mut Seen) -> Look {
    let held = held();
    let Date([.., hour, minute, second, _]) = get(CLOCK);
    let mut look = Look {
        held,
        owned: false,
        changing: false,
        ordinary: false,
        second: ((hour * 60 + minute) * 60 + second).max(0),
    };
    if held == Held::NOT {
        look.changing = get::<i32>(TIMED) != -1;
        return look;
    }
    look.owned =
        story_has_the_weather(seen) || get::<u32>(SEASON) >= SEASONS || get::<i32>(OVERRIDE) >= 0;
    look.changing =
        get::<i32>(TIMED) != -1 || get::<i32>(HOLD_UNTIL) > 0 || get::<i32>(BLEND_FROM) != -1;
    look.ordinary = Types::of_title(seen).is_some_and(|types| {
        // A frozen weather keeps up what is on screen.
        let on_screen = [get::<i32>(PREV), get::<i32>(NEXT)].map(|t| (held.frozen, t));
        [(held.forced >= 0, held.forced)]
            .into_iter()
            .chain(on_screen.into_iter().filter(|(_, t)| *t != -1))
            .filter(|(counts, _)| *counts)
            .all(|(_, t)| {
                usize::try_from(t)
                    .ok()
                    .and_then(|t| types.kind(t, seen))
                    .is_some_and(|kind| ORDINARY.contains(&kind))
            })
    });
    look
}

/// After the title's update: lets go of a lock that was left behind.
pub(super) fn after() {
    // The update has one thread; a second would find this taken.
    let Ok(mut state) = WATCH.try_lock() else {
        return;
    };
    let (watch, seen) = &mut *state;
    seen.roots();
    let now = Instant::now();
    let Some(left) = watch.look(now, look_now(seen)) else {
        return;
    };
    match let_go(watch.held, seen) {
        Some(true) => {
            watch.gone(now);
            DONE[1 + left as usize].fetch_add(1, Relaxed);
        }
        // Changed meanwhile: the next look sees it.
        Some(false) => {}
        None => {
            DONE[3].fetch_add(1, Relaxed);
        }
    }
}

/// The release of the lock that is there now, if it may go, without the wait:
/// for `tests/title_fixes.rs`, which runs it on the title's own code.
#[doc(hidden)]
pub fn let_go_now() -> Option<bool> {
    let_go(held(), &mut Seen::new())
}

/// Gives the weather back as the script's "clear" does, if all is still as it
/// was seen. `None`: a lock is busy.
fn let_go(was: Held, seen: &mut Seen) -> Option<bool> {
    // The scripts' lock first: a command of a script may start a timeline.
    let _scripts = Taken::now(SCRIPT_LOCK)?;
    let _weather = Taken::now(WEATHER_LOCK)?;
    let now = look_now(seen);
    if now.held != was || now.owned || now.changing || !now.ordinary {
        return Some(false);
    }
    if was.forced >= 0 {
        // To the schedule where it has this type, else to another over time.
        // Either way ends a freeze too.
        title_fn!(HAND_BACK => extern "win64" fn(i32, u8) -> u64)(was.forced, 1);
    } else {
        title_fn!(FREEZE => extern "win64" fn(u8) -> u64)(0);
    }
    Some(true)
}

/// The title's lock: its word (the owner's thread above, holders and sleepers
/// below), and how often the owner has it.
#[repr(C)]
struct Lock {
    word: AtomicU64,
    _unknown: u64,
    count: AtomicU32,
}

impl Lock {
    const FREE: u64 = 0xFFFF_FFFF_0000_0000;

    /// Takes it as the title's first try does, or once more if it is this
    /// thread's. Never waits.
    fn try_take(&self, me: u32) -> bool {
        if (self.word.load(Acquire) >> 32) as u32 == me {
            self.count.fetch_add(1, Relaxed);
            return true;
        }
        let mine = u64::from(me) << 32 | 1;
        let took = self
            .word
            .compare_exchange(Self::FREE, mine, Acquire, Relaxed)
            .is_ok();
        if took {
            self.count.store(1, Relaxed);
        }
        took
    }
}

/// A lock of the title's that this thread has, until it is dropped.
pub(super) struct Taken(usize);

impl Taken {
    pub(super) fn now(at: usize) -> Option<Taken> {
        let at = title(at);
        // SAFETY: the title's lock (planning compared its use and how it is
        // taken), which its threads change only by atomic means.
        let lock = unsafe { &*(at as *const Lock) };
        // Made only once it is taken: its drop gives the lock back.
        lock.try_take(this_thread()).then(|| Taken(at))
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        title_fn!(UNLOCK => extern "win64" fn(usize))(self.0);
    }
}

#[cfg(windows)]
fn this_thread() -> u32 {
    // SAFETY: no conditions. The title numbers its threads by the same call.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// The hooks run on Windows only.
#[cfg(not(windows))]
fn this_thread() -> u32 {
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAIN: Held = Held {
        forced: 8,
        frozen: false,
    };

    /// Play at ten frames a second, a second of the clock each time.
    struct Play {
        watch: Watch,
        now: Instant,
        second: i32,
    }

    impl Play {
        fn new() -> Play {
            Play {
                watch: Watch::new(),
                now: Instant::now(),
                second: 0,
            }
        }

        /// The first answer within `secs`, and after how many seconds.
        fn run(&mut self, secs: u64, look: Look) -> Option<(u64, Left)> {
            for i in 0..secs * 10 {
                self.now += Duration::from_millis(100);
                self.second += 1;
                let second = self.second;
                if let Some(left) = self.watch.look(self.now, Look { second, ..look }) {
                    return Some((i / 10, left));
                }
            }
            None
        }
    }

    const FREE: Look = Look {
        held: Held::NOT,
        owned: false,
        changing: false,
        ordinary: false,
        second: 0,
    };
    const LOCKED: Look = Look {
        held: RAIN,
        ordinary: true,
        ..FREE
    };
    const IN_MISSION: Look = Look {
        owned: true,
        ..LOCKED
    };
    const CHANGING: Look = Look {
        changing: true,
        ..LOCKED
    };

    #[test]
    fn a_lock_is_let_go_after_a_mission_and_later_without_one() {
        let mut p = Play::new();
        assert_eq!(p.run(5_000, FREE), None);
        assert_eq!(p.run(5_000, IN_MISSION), None);
        let (after, left) = p.run(5_000, LOCKED).unwrap();
        assert!((119..=121).contains(&after), "{after}");
        assert_eq!(left, Left::ByMission);
        // Until it is gone, every look says so.
        assert_eq!(p.run(1, LOCKED), Some((0, Left::ByMission)));

        let mut p = Play::new();
        assert_eq!(p.run(1, FREE), None);
        let (after, left) = p.run(5_000, LOCKED).unwrap();
        assert!((599..=601).contains(&after), "{after}");
        assert_eq!(left, Left::Alone);
    }

    #[test]
    fn the_storys_weather_is_never_let_go() {
        let storm = Look {
            ordinary: false,
            ..LOCKED
        };
        let mut p = Play::new();
        assert_eq!(p.run(20_000, storm), None);
        let owned = Look {
            owned: true,
            ..storm
        };
        assert_eq!(p.run(100, owned), None);
        assert_eq!(p.run(20_000, storm), None);
        for story in [
            0x320D_0951, // hurricane
            0x6515_D1FA, // tropical storm
            0x75A9_E268, // hail
            0xB17F_6111, // sandstorm
            0,           // no name
        ] {
            assert!(!ORDINARY.contains(&story), "{story:#x}");
        }
    }

    #[test]
    fn a_change_a_new_type_and_a_stopped_clock_start_again_or_wait() {
        let mut p = Play::new();
        p.run(1, FREE);
        assert_eq!(p.run(590, LOCKED), None);
        assert_eq!(p.run(1, CHANGING), None);
        assert_eq!(p.run(590, LOCKED), None);
        let other = Look {
            held: Held {
                forced: 9,
                frozen: false,
            },
            ..LOCKED
        };
        assert_eq!(p.run(590, other), None);
        // Paused for an hour: that is no play.
        for _ in 0..36_000 {
            p.now += Duration::from_millis(100);
            let second = p.second;
            assert_eq!(p.watch.look(p.now, Look { second, ..other }), None);
        }
        // One long frame, a load, counts for a quarter of a second.
        p.now += Duration::from_secs(3_600);
        assert_eq!(p.run(3, other), None);
        assert!(p.run(20, other).is_some());
    }

    #[test]
    fn a_lock_that_comes_back_is_kept() {
        let mut p = Play::new();
        p.run(1, FREE);
        assert!(p.run(700, LOCKED).is_some());
        p.watch.gone(p.now);
        // Our way back takes a while with the type still forced.
        assert_eq!(p.run(45, CHANGING), None);
        assert_eq!(p.run(2, FREE), None);
        assert_eq!(p.run(20_000, LOCKED), None);
        // The script leaves a gap now and then.
        assert_eq!(p.run(3, FREE), None);
        assert_eq!(p.run(20_000, LOCKED), None);
        // Gone for longer: another lock, though of the same type.
        assert_eq!(p.run(60, FREE), None);
        assert!(p.run(700, LOCKED).is_some());
    }

    #[test]
    fn a_lock_is_taken_as_the_title_takes_it() {
        let lock = |word, count| Lock {
            word: AtomicU64::new(word),
            _unknown: 0,
            count: AtomicU32::new(count),
        };
        let now = |l: &Lock| (l.word.load(Relaxed), l.count.load(Relaxed));
        let free = lock(Lock::FREE, 0);
        assert!(free.try_take(5));
        assert_eq!(now(&free), (5 << 32 | 1, 1));
        assert!(free.try_take(5));
        assert_eq!(now(&free), (5 << 32 | 1, 2));
        assert!(!free.try_take(6));
        assert_eq!(now(&free), (5 << 32 | 1, 2));
        // Free, but others are about to wake: theirs.
        let woken = lock(Lock::FREE | 2, 0);
        assert!(!woken.try_take(5));
        assert_eq!(now(&woken), (Lock::FREE | 2, 0));
    }

    /// The jumps of the two rewrites, and the data that they name.
    #[test]
    fn the_rewrites_name_what_the_title_named() {
        let to = |at: usize, code: &[u8], end: usize| {
            let d = i32::from_le_bytes(code[end - 4..end].try_into().unwrap());
            (at + end).wrapping_add_signed(d as isize)
        };
        assert_eq!(to(CLEAR, &CLEAR_CODE, 11), HAND_BACK);
        assert_eq!(to(CLEAR, &CLEAR_NEW, 19), HAND_BACK);
        // The byte is the last of its instruction.
        let stay = to(CLEAR, &CLEAR_NEW, 10) + 1;
        assert_eq!(stay, 0xAB4_61C5);
        let patterns = to(DAY_BEFORE, &DAY_BEFORE_CODE, 25);
        assert_eq!(to(DAY_BEFORE, &DAY_BEFORE_NEW, 27), patterns);
    }
}
