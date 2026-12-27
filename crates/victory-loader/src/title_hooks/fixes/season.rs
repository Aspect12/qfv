//! A season that stays behind the story.
//!
//! The weather is drawn from the schedule of a season: four of them, with an
//! early and a late half each. Nothing in the title's own code moves it: a
//! script sets it, by the chapter that the story has reached, and a save keeps
//! what was set. Where the script did not (or a save is from before it did),
//! the season stays behind for good. (That it does for the first chapter was
//! seen in a save of ours; that it does not for the later ones is what others
//! report. Where it does, there is nothing to do here.)
//!
//! This asks for the season of the chapter ([`STORY`]) with the title's
//! function that the script's command runs, so that the title does all else
//! that belongs to it. What goes into a save by that is what the script would
//! have put there: the names of a season and of its half, which the title
//! looks up in its own table (and leaves out if they are not in it).
//!
//! Since a save keeps it, [`Story`] is careful:
//!
//! - **Only forward**, and only from a season that a chapter has or from the
//!   one of the start. Any other was picked on purpose. If the season is right
//!   already, nothing is done.
//! - **Never over a script.** A season that changes in play is a script's: it
//!   stays until the next chapter or load.
//! - **Only in quiet play** ([`QUIET`] of it, since the last load, chapter or
//!   change): no mission, cutscene, activity, forced or changing weather.
//! - **Never by another save's story.** The list of what is true of the story
//!   outlives a load unless the title clears it. A late list on an early save
//!   would move that save for good. So the title's load and its clear are both
//!   watched, and a list that was in play and was not cleared before the load
//!   is not believed. The same goes for a clock that is a day or more back
//!   without a load: a new game.
//!
//! The chapters and their seasons were found by the authors of VI-Patch's
//! "Weather fix" (ZiZc3, TaPiOn-, idarius); that they are the chapters is also
//! what the makers of save editors found. Followed here: sov87/larp-weather-fix
//! 4a675df and Tequila 207a096 (`weather.rs`: forward only, not beside a
//! script), and ka1qux/clancy-larp 1409975 (`weather.rs`: a list that was not
//! cleared, and the wait for quiet play), all GPL-3.0-or-later.

use std::sync::Mutex;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicUsize,
    Ordering::{Relaxed, SeqCst},
};
use std::time::{Duration, Instant};

use super::super::{Class, Draft, Hook, Refused, title};
use super::weather::{self, Date, Taken, title_fn};
use super::weather_update::{
    self, FORCED, OVERRIDE, Seen, TIMED, Use, get, named, story_has_the_weather,
};

pub static HOOK: Hook = Hook {
    name: "season-sync",
    switch: "VICTORY_FIX_SEASON_SYNC",
    class: Class::Fix,
    what: "the weather's season follows the story's chapter",
    plan,
    live: None,
    report: Some(report),
};

/// The seasons (24 bytes each), and how many there are (`u16`).
const SEASONS: usize = 0xAB4_6538;
const SEASON_COUNT: usize = 0xAB4_6540;
/// A byte: a script has said that a mission is on.
const MISSION: usize = 0x98F_84A8;

/// `name(out)`: of the season, and of its half.
const SEASON_NAME: usize = 0x237_08F0;
const HALF_NAME: usize = 0x237_0910;
/// `set(season, half)`, by their names.
const SET: usize = 0x237_0890;
/// `is_true(fact) -> bool`: whether it is in the list of the story.
const IS_TRUE: usize = 0xF_CE80;

pub(super) const USES: &[Use] = &[
    (
        0x237_0FAE,
        &[0x48, 0x8B, 0x0D, 0x83, 0x55, 0x7D, 0x08],
        SEASONS,
    ),
    (
        0x236_FB3C,
        &[0x0F, 0xB7, 0x15, 0xFD, 0x69, 0x7D, 0x08],
        SEASON_COUNT,
    ),
    (0x3E9_5DD0, &[0x88, 0x0D, 0xD2, 0x26, 0xA6, 0x05], MISSION),
    // What a save gets, and what is done with it at a load.
    (0x288_0D02, &[0xE8, 0xE9, 0xFB, 0xAE, 0xFF], SEASON_NAME),
    (0x288_0D14, &[0xE8, 0xF7, 0xFB, 0xAE, 0xFF], HALF_NAME),
    (0x288_0D90, &[0xE8, 0xFB, 0xFA, 0xAE, 0xFF], SET),
    // The same function by a script's command.
    (0x3E9_5280, &[0xE9, 0x0B, 0xB6, 0x4D, 0xFE], SET),
    (0x2C0_F18F, &[0xE8, 0xEC, 0xDC, 0x4E, 0xFD], IS_TRUE),
];

/// The clock and the season from a save: push rsi ; sub rsp, 20h.
const LOAD: usize = 0x288_0D50;
const LOAD_ENTRY: [u8; 5] = [0x56, 0x48, 0x83, 0xEC, 0x20];
/// The story's list, cleared: push r14 ; push rsi ; push rdi ; push rbp ; push
/// rbx.
const CLEAR: usize = 0x3B2_6250;
const CLEAR_ENTRY: [u8; 6] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

/// The addresses to go on at after the detours.
static LOAD_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static CLEAR_ORIGINAL: AtomicUsize = AtomicUsize::new(0);

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    named(d, "season's data", USES)?;
    weather::relies_on(d)?;
    let f = load as *const () as usize;
    let original = d.detour("season from a save", LOAD, &LOAD_ENTRY, f)?;
    LOAD_ORIGINAL.store(original, Relaxed);
    let f = clear as *const () as usize;
    let original = d.detour("story's list cleared", CLEAR, &CLEAR_ENTRY, f)?;
    CLEAR_ORIGINAL.store(original, Relaxed);
    weather_update::plan(d)?;
    Ok("only forward, in quiet play".into())
}

/// A season's half, by the names.
type Half = (u32, u32);

const WINTER: u32 = 0x3EAC_282A;
const SPRING: u32 = 0x6A4F_DBC9;
const SUMMER: u32 = 0x91F6_D955;
const AUTUMN: u32 = 0x6C51_F409;

/// The season that a game starts in.
const START: Half = (WINTER, 0xB0DC_B669);
/// What is true of the story from each chapter on, and the chapter's season.
const STORY: [(u32, Half, &str); 5] = [
    (0x0161_2DBB, (WINTER, 0xD74C_17E3), "late winter"),
    (0x63F7_F2EB, (SPRING, 0x011C_FBC6), "early spring"),
    (0x35C1_167E, (SPRING, 0x6F9D_6D8A), "late spring"),
    (0x47B0_3A5C, (SUMMER, 0xE402_EEEA), "early summer"),
    (0x9817_5B29, (AUTUMN, 0xB0F3_4E0C), "early autumn"),
];

/// The chapter that a season belongs to, 0 for the start's; none for a season
/// that no chapter has.
fn chapter_of(half: Half) -> Option<usize> {
    if half == START {
        return Some(0);
    }
    STORY.iter().position(|(_, h, _)| *h == half).map(|i| i + 1)
}

fn name_of(half: Half) -> &'static str {
    match chapter_of(half) {
        Some(0) => "early winter",
        Some(chapter) => STORY[chapter - 1].2,
        None => "a season of no chapter",
    }
}

/// How much quiet play it takes.
const QUIET: Duration = Duration::from_secs(30);
/// How often is looked, and the most that one look counts for.
const EACH: Duration = Duration::from_secs(1);
const MOST: Duration = Duration::from_millis(1_500);
/// Asks that the title did not follow, before it is left alone.
const ASKS: u32 = 3;
const DAY: i64 = 24 * 60 * 60;

/// Whose story the list is. Written by the title's load and clear on their
/// threads, without a lock.
struct List {
    /// It was in play since it was last cleared.
    played: AtomicBool,
    /// It is the story of the game that is on.
    believed: AtomicBool,
    /// Counts loads and clears.
    turns: AtomicU32,
}

impl List {
    const fn new() -> List {
        List {
            played: AtomicBool::new(false),
            believed: AtomicBool::new(true),
            turns: AtomicU32::new(0),
        }
    }

    fn cleared(&self) {
        self.played.store(false, SeqCst);
        self.believed.store(true, SeqCst);
        self.turns.fetch_add(1, SeqCst);
    }

    fn loaded(&self) {
        self.believed.store(!self.played.load(SeqCst), SeqCst);
        self.turns.fetch_add(1, SeqCst);
    }
}

/// One look at the game.
#[derive(Clone, Copy, Debug)]
struct Look {
    /// The furthest chapter that the list has, from 1; 0 for none.
    chapter: usize,
    half: Half,
    /// Nobody has the weather: no mission, no cutscene, nothing forced or
    /// under way.
    quiet: bool,
    /// The clock in seconds, for comparing.
    clock: i64,
}

/// Decides when the season is asked for, and which.
struct Story {
    turn: u32,
    looked: Option<Instant>,
    /// The chapter, season and clock of the last look.
    was: Option<(usize, Half, i64)>,
    quiet: Duration,
    /// A script has changed the season in this chapter.
    picked: bool,
    asks: u32,
}

impl Story {
    const fn new() -> Story {
        Story {
            turn: 0,
            looked: None,
            was: None,
            quiet: Duration::ZERO,
            picked: false,
            asks: 0,
        }
    }

    /// The chapter whose season is to be set now.
    fn look(&mut self, now: Instant, l: Look, list: &List) -> Option<usize> {
        let turn = list.turns.load(SeqCst);
        if turn != self.turn {
            *self = Story {
                turn,
                looked: self.looked,
                ..Story::new()
            };
        }
        let passed = self.looked.map_or(Duration::ZERO, |t| {
            now.saturating_duration_since(t).min(MOST)
        });
        self.looked = Some(now);
        let was = self.was.replace((l.chapter, l.half, l.clock));
        let (chapter, half, clock) = was?;
        if l.clock < clock - DAY {
            // Not a load, so a new game, with the old one's list.
            list.believed.store(!list.played.load(SeqCst), SeqCst);
        }
        if chapter != l.chapter {
            (self.picked, self.asks, self.quiet) = (false, 0, Duration::ZERO);
        }
        if half != l.half {
            self.picked = chapter == l.chapter;
            self.quiet = Duration::ZERO;
        }
        if !l.quiet {
            self.quiet = Duration::ZERO;
            return None;
        }
        if l.clock == clock {
            return None; // paused
        }
        self.quiet += passed;
        if self.quiet < QUIET {
            return None;
        }
        if l.chapter > 0 {
            list.played.store(true, SeqCst);
        }
        if list.turns.load(SeqCst) != turn {
            // Loaded or cleared meanwhile: all of it may be another game's.
            list.played.store(false, SeqCst);
            return None;
        }
        let ahead = chapter_of(l.half).is_some_and(|of| of < l.chapter);
        let may = !self.picked && self.asks < ASKS && list.believed.load(SeqCst);
        (ahead && may).then_some(l.chapter)
    }

    /// The title was asked, and has this season now.
    fn asked(&mut self, half: Half) {
        self.asks += 1;
        self.quiet = Duration::ZERO;
        if let Some(was) = &mut self.was {
            was.1 = half;
        }
    }
}

static LIST: List = List::new();
static STATE: Mutex<(Story, Seen)> = Mutex::new((Story::new(), Seen::new()));

/// For the log: the season's names, the chapter, the quiet seconds, and how
/// often a season was set.
static NOW: [AtomicU32; 5] = [const { AtomicU32::new(0) }; 5];

fn report() -> String {
    let [season, half, chapter, quiet, set] = [0, 1, 2, 3, 4].map(|i| NOW[i].load(Relaxed));
    if season == 0 {
        return "no season yet".into();
    }
    let list = match LIST.believed.load(SeqCst) {
        true => "",
        false => ", its list may be another save's: nothing is set",
    };
    format!(
        "{} in chapter {chapter}, quiet for {quiet} s, set {set} times{list}",
        name_of((season, half))
    )
}

extern "win64" fn load(from: usize) -> u64 {
    // SAFETY: the title's function, moved by the plan; no title code runs
    // before the plan is made.
    let done = unsafe {
        let original: extern "win64" fn(usize) -> u64 =
            std::mem::transmute(LOAD_ORIGINAL.load(Relaxed));
        original(from)
    };
    LIST.loaded();
    done
}

extern "win64" fn clear() -> u64 {
    // SAFETY: as above.
    let done = unsafe {
        let original: extern "win64" fn() -> u64 =
            std::mem::transmute(CLEAR_ORIGINAL.load(Relaxed));
        original()
    };
    LIST.cleared();
    done
}

/// The season by its names; none while there are no seasons.
fn half_now(seen: &mut Seen) -> Option<Half> {
    let seasons: usize = get(SEASONS);
    let count = usize::from(get::<u16>(SEASON_COUNT));
    let [season, half]: [u32; 2] = get(weather::SEASON);
    let record = seasons + 24 * season as usize;
    if seasons == 0 || season as usize >= count || !seen.has(record, 24, false) {
        return None;
    }
    // SAFETY: the record of a season: its halves are at 8, their count at 16.
    let (halves, of) = unsafe {
        (
            ((record + 8) as *const usize).read_volatile(),
            ((record + 16) as *const u16).read_volatile(),
        )
    };
    if half >= u32::from(of) || !seen.has(halves + 40 * half as usize, 40, false) {
        return None;
    }
    let name = |at: usize| {
        let mut name = 0;
        title_fn!(at => extern "win64" fn(*mut u32))(&mut name);
        name
    };
    Some((name(SEASON_NAME), name(HALF_NAME)))
}

/// A look at the game, under the scripts' lock: their commands write the list.
fn look_now(seen: &mut Seen) -> Option<Look> {
    let half = half_now(seen)?;
    let is_true = |fact| title_fn!(IS_TRUE => extern "win64" fn(u32) -> u8)(fact) != 0;
    let chapter = STORY.iter().rposition(|(fact, ..)| is_true(*fact));
    let held = get::<i32>(FORCED) >= 0
        || get::<u8>(weather::FROZEN) != 0
        || get::<i32>(OVERRIDE) >= 0
        || get::<i32>(TIMED) != -1
        || get::<i32>(weather::BLEND_FROM) != -1
        || get::<i32>(weather::HOLD_UNTIL) > 0;
    Some(Look {
        chapter: chapter.map_or(0, |i| i + 1),
        half,
        quiet: !held && get::<u8>(MISSION) == 0 && !story_has_the_weather(seen),
        clock: seconds(get(weather::CLOCK)),
    })
}

/// Grows with the date; months of 31 days, as it is only compared.
fn seconds(Date([_, day, month, year, hour, minute, second, _]): Date) -> i64 {
    let [day, month, year] = [day, month, year].map(i64::from);
    let days = (year * 12 + month) * 31 + day;
    days * DAY + i64::from((hour * 60 + minute) * 60 + second)
}

/// After the title's weather update, on its thread.
pub(super) fn after() {
    // The update has one thread; a second would find this taken.
    let Ok(mut state) = STATE.try_lock() else {
        return;
    };
    let (story, seen) = &mut *state;
    let now = Instant::now();
    if story
        .looked
        .is_some_and(|t| now.saturating_duration_since(t) < EACH)
    {
        return;
    }
    // Busy: the next frame. (The scripts' first, as in `weather`.)
    let Some(_scripts) = Taken::now(weather::SCRIPT_LOCK) else {
        return;
    };
    seen.roots();
    let Some(look) = look_now(seen) else {
        story.looked = Some(now);
        return;
    };
    let wanted = story.look(now, look, &LIST);
    let mut half = look.half;
    if let Some(chapter) = wanted
        && let Some(_weather) = Taken::now(weather::WEATHER_LOCK)
    {
        half = set(chapter, seen).unwrap_or(half);
        story.asked(half);
        NOW[4].fetch_add(u32::from(half != look.half), Relaxed);
    }
    let quiet = story.quiet.as_secs() as u32;
    let figures = [half.0, half.1, look.chapter as u32, quiet];
    for (to, figure) in NOW.iter().zip(figures) {
        to.store(figure, Relaxed);
    }
}

/// Asks the title for a chapter's season, and gets what it has then.
fn set(chapter: usize, seen: &mut Seen) -> Option<Half> {
    let (_, (season, half), _) = STORY[chapter - 1];
    title_fn!(SET => extern "win64" fn(u32, u32) -> u64)(season, half);
    half_now(seen)
}

/// For `tests/title_fixes.rs`: the look and, without the wait, what follows
/// from it. The chapter that was found, and the season's names before and after.
#[doc(hidden)]
pub fn sync_now() -> Option<(usize, Half, Half)> {
    let seen = &mut Seen::new();
    let _scripts = Taken::now(weather::SCRIPT_LOCK)?;
    let look = look_now(seen)?;
    let behind = chapter_of(look.half).is_some_and(|of| of < look.chapter);
    let _weather = Taken::now(weather::WEATHER_LOCK)?;
    let after = match look.quiet && behind && LIST.believed.load(SeqCst) {
        true => set(look.chapter, seen)?,
        false => look.half,
    };
    Some((look.chapter, look.half, after))
}

/// For `tests/title_fixes.rs`: the list counts as played.
#[doc(hidden)]
pub fn played() {
    LIST.played.store(true, SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Play, a look a second; a second is twelve of the clock's.
    struct Play {
        story: Story,
        list: List,
        now: Instant,
        look: Look,
    }

    fn half(chapter: usize) -> Half {
        match chapter {
            0 => START,
            n => STORY[n - 1].1,
        }
    }

    impl Play {
        fn new(chapter: usize, season: usize) -> Play {
            Play {
                story: Story::new(),
                list: List::new(),
                now: Instant::now(),
                look: Look {
                    chapter,
                    half: half(season),
                    quiet: true,
                    clock: 100 * DAY,
                },
            }
        }

        /// The first answer within `secs`, and after how many. (The first look
        /// after a start or a load only learns where the game is.)
        fn run(&mut self, secs: u64) -> Option<(u64, usize)> {
            for i in 1..=secs {
                self.now += Duration::from_secs(1);
                self.look.clock += 12;
                if let Some(chapter) = self.story.look(self.now, self.look, &self.list) {
                    return Some((i, chapter));
                }
            }
            None
        }

        fn load(&mut self, chapter: usize, season: usize) {
            self.list.loaded();
            (self.look.chapter, self.look.half) = (chapter, half(season));
        }
    }

    #[test]
    fn the_season_goes_forward_to_the_chapters() {
        for chapter in 0..=5 {
            for season in 0..=5 {
                let mut p = Play::new(chapter, season);
                let want = (season < chapter).then_some((31, chapter));
                assert_eq!(p.run(100), want, "season {season} in chapter {chapter}");
            }
        }
        // Once it is there, no more.
        let mut p = Play::new(3, 0);
        assert!(p.run(100).is_some());
        p.story.asked(half(3));
        p.look.half = half(3);
        assert_eq!(p.run(1_000), None);
        // The next chapter.
        p.look.chapter = 4;
        assert_eq!(p.run(100), Some((30, 4)));
    }

    #[test]
    fn a_season_of_no_chapter_stays() {
        let mut p = Play::new(5, 0);
        for other in [(SUMMER, 0x968B_63D3), (WINTER, 1), (77, START.1), (0, 0)] {
            assert_eq!(chapter_of(other), None);
            p = Play::new(5, 0);
            p.look.half = other;
            assert_eq!(p.run(1_000), None);
        }
        assert!(p.story.asks == 0);
    }

    #[test]
    fn a_script_has_the_last_word_until_the_next_chapter_or_load() {
        // A script sets the season itself, soon after the chapter begins.
        let mut p = Play::new(1, 1);
        assert_eq!(p.run(100), None);
        p.look.chapter = 2;
        assert_eq!(p.run(20), None);
        p.look.half = half(2);
        assert_eq!(p.run(1_000), None);
        // It takes a step back on purpose.
        p.look.half = half(1);
        assert_eq!(p.run(1_000), None);
        p.look.chapter = 3;
        assert_eq!(p.run(100), Some((30, 3)));

        let mut p = Play::new(2, 2);
        assert_eq!(p.run(100), None);
        p.look.half = half(1);
        assert_eq!(p.run(1_000), None);
        p.list.cleared();
        p.load(2, 1);
        assert_eq!(p.run(100), Some((31, 2)));
    }

    #[test]
    fn it_waits_for_quiet_play() {
        let mut p = Play::new(4, 0);
        for _ in 0..5 {
            assert_eq!(p.run(25), None);
            p.look.quiet = false;
            assert_eq!(p.run(1), None);
            p.look.quiet = true;
        }
        // Paused: the clock stands still.
        assert_eq!(p.run(20), None);
        for _ in 0..1_000 {
            p.now += Duration::from_secs(1);
            assert_eq!(p.story.look(p.now, p.look, &p.list), None);
        }
        // A long frame is not play.
        p.now += Duration::from_secs(1_000);
        assert_eq!(p.run(8), None);
        assert!(p.run(5).is_some());
    }

    /// The reason for all the care: a late list on an early save.
    #[test]
    fn another_saves_story_is_not_believed() {
        // Chapter 5 is played; then a save of chapter 1 is loaded and the list
        // is not cleared.
        let mut p = Play::new(5, 5);
        assert_eq!(p.run(100), None);
        p.load(5, 1);
        assert_eq!(p.run(10_000), None);
        // Nor after another such load.
        p.load(5, 1);
        assert_eq!(p.run(10_000), None);
        // Cleared before the load, as the title does it.
        p.list.cleared();
        p.load(1, 0);
        assert_eq!(p.run(100), Some((31, 1)));
        // A clear alone (a new game) starts afresh too.
        let mut p = Play::new(5, 5);
        p.run(100);
        p.list.cleared();
        (p.look.chapter, p.look.half) = (0, START);
        assert_eq!(p.run(10_000), None);
        p.look.chapter = 1;
        assert_eq!(p.run(100), Some((30, 1)));
    }

    #[test]
    fn a_new_game_with_the_old_list_is_not_believed() {
        let mut p = Play::new(5, 5);
        p.run(100);
        p.look.half = START;
        p.look.clock -= 60 * DAY;
        assert_eq!(p.run(10_000), None);
        assert!(!p.list.believed.load(SeqCst));
        // An hour back, as a mission may set it, is no new game.
        let mut p = Play::new(2, 2);
        p.run(100);
        p.look.clock -= DAY / 24;
        p.look.chapter = 3;
        assert_eq!(p.run(100), Some((30, 3)));
    }

    #[test]
    fn a_list_seen_only_while_loading_is_not_played() {
        // The list comes before the season of the same save.
        let mut p = Play::new(3, 0);
        assert_eq!(p.run(20), None);
        p.load(3, 1);
        assert_eq!(p.run(100), Some((31, 3)));
    }

    #[test]
    fn a_title_that_does_not_follow_is_left_alone() {
        let mut p = Play::new(3, 0);
        let mut asks = 0;
        while p.run(1_000).is_some() {
            p.story.asked(START);
            asks += 1;
        }
        assert_eq!(asks, ASKS);
    }
}
