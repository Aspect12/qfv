//! The title's weather update, where [`super::weather`], [`super::rain`] and
//! [`super::season`] work: one detour for the three, the weather's data that
//! they share, and a look at the title's memory that cannot fault.
//!
//! Any of them may be left out. Each asks for the detour as if it were alone
//! ([`Draft::shared_detour`]), and [`update`] runs the parts of those that are
//! in ([`installed`]).
//!
//! The order in a frame (Tequila's): an expired hold ends, the title's own
//! update, the rain for the weather that it chose, a look at whether a lock was
//! left behind, and one at the season. All of it is on the thread of the title's update.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use super::super::{Draft, Refused, installed, title};
use super::{rain, season, weather};

/// `update()`: push rsi ; sub rsp, 50h.
pub(super) const UPDATE: usize = 0x237_0F50;
const UPDATE_ENTRY: [u8; 5] = [0x56, 0x48, 0x83, 0xEC, 0x50];

/// An instruction of the title that names a place that a fix uses: where it
/// is, its bytes, and the place. Its operand is the proof of the place's
/// offset (`uses_name_their_places`), and planning compares the bytes.
pub(super) type Use = (usize, &'static [u8], usize);

/// The types: how many, and the pointer to their records.
pub(super) const TYPE_COUNT: usize = 0xAB4_5E80;
pub(super) const TYPES: usize = 0xAB4_5EB8;
/// The types on screen: from, to (-1: none), and how far (0 to 1).
pub(super) const PREV: usize = 0xAB4_6190;
pub(super) const NEXT: usize = 0xAB4_6194;
pub(super) const INTERP: usize = 0xAB4_6198;
/// A script's timed change: its type (-1: none) and weight.
pub(super) const TIMED: usize = 0xAB4_61B0;
pub(super) const TIMED_WEIGHT: usize = 0xAB4_61BC;
/// The type that a script forced (-1: none).
pub(super) const FORCED: usize = 0xAB4_61CC;
/// The type that stands over all others (-1: none).
pub(super) const OVERRIDE: usize = 0xAB4_6418;
/// A byte: a mission is on.
pub(super) const ON_MISSION: usize = 0x9E4_0E38;
/// The pointer to the manager of the atmosphere presets that missions and
/// cutscenes bring; how many are on is its second word.
pub(super) const PRESETS: usize = 0x856_E340;

const USES: [Use; 11] = [
    (0xB0_C9C8, &[0x8B, 0x0D, 0xB2, 0x94, 0x03, 0x0A], TYPE_COUNT),
    (
        0xB0_C9EC,
        &[0x48, 0x8B, 0x0D, 0xC5, 0x94, 0x03, 0x0A],
        TYPES,
    ),
    (0xB0_C9D2, &[0x8B, 0x15, 0xB8, 0x97, 0x03, 0x0A], PREV),
    (0x237_1083, &[0x89, 0x05, 0x0B, 0x51, 0x7D, 0x08], NEXT),
    (0xB0_CA2C, &[0x8B, 0x05, 0x66, 0x97, 0x03, 0x0A], INTERP),
    (0x237_1B69, &[0x8B, 0x0D, 0x41, 0x46, 0x7D, 0x08], TIMED),
    (
        0x237_1BCD,
        &[0xC5, 0xFA, 0x11, 0x05, 0xE7, 0x45, 0x7D, 0x08],
        TIMED_WEIGHT,
    ),
    (
        0x237_0F9B,
        &[0x83, 0x3D, 0x2A, 0x52, 0x7D, 0x08, 0x00],
        FORCED,
    ),
    (0x237_1079, &[0x8B, 0x05, 0x99, 0x53, 0x7D, 0x08], OVERRIDE),
    (
        0x3E9_5DE0,
        &[0x38, 0x0D, 0x52, 0xB0, 0xFA, 0x05],
        ON_MISSION,
    ),
    (
        0x17F_9695,
        &[0x48, 0x8B, 0x05, 0xA4, 0x4C, 0xD7, 0x06],
        PRESETS,
    ),
];

/// The title multiplies a type's index by this to find its record.
const STRIDE_AT: usize = 0xB0_C9F3;
const STRIDE_CODE: [u8; 4] = [0x48, 0x6B, 0xD2, 0x38];

/// The title's code before its update, and the address to go on at.
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

/// Asks for the detour, for a fix that has planned all else that it needs.
pub(super) fn plan(d: &mut Draft) -> Result<(), Refused> {
    named(d, "weather data", &USES)?;
    d.relies_on("weather type's record", STRIDE_AT, &STRIDE_CODE)?;
    let hook = update as *const () as usize;
    if let Some(original) = d.shared_detour("weather update", UPDATE, &UPDATE_ENTRY, hook)? {
        ORIGINAL.store(original, Relaxed);
    }
    Ok(())
}

/// Compares the bytes of all `uses`.
pub(super) fn named(d: &Draft, what: &'static str, uses: &[Use]) -> Result<(), Refused> {
    uses.iter()
        .try_for_each(|(at, code, _)| d.relies_on(what, *at, code))
}

/// Which of the three fixes are in.
#[derive(Clone, Copy)]
struct Parts {
    weather: bool,
    rain: bool,
    season: bool,
}

/// The title's update with the parts of the fixes around it.
extern "win64" fn update() {
    static PARTS: OnceLock<Parts> = OnceLock::new();
    let parts = *PARTS.get_or_init(|| {
        let has = |name| installed().contains(&name);
        Parts {
            weather: has(weather::HOOK.name),
            rain: has(rain::HOOK.name),
            season: has(season::HOOK.name),
        }
    });
    around(
        parts,
        weather::before,
        || {
            // SAFETY: the title's function, moved by the plan; no title code
            // runs before the plan is made.
            unsafe {
                let original: extern "win64" fn() = std::mem::transmute(ORIGINAL.load(Relaxed));
                original();
            }
        },
        rain::after,
        weather::after,
        season::after,
    );
}

fn around(
    parts: Parts,
    hold: impl FnOnce(),
    original: impl FnOnce(),
    rain: impl FnOnce(),
    lock: impl FnOnce(),
    season: impl FnOnce(),
) {
    if parts.weather {
        hold();
    }
    original();
    if parts.rain {
        rain();
    }
    if parts.weather {
        lock();
    }
    if parts.season {
        season();
    }
}

/// A figure of the title's own data.
pub(super) fn get<T: Copy>(at: usize) -> T {
    // SAFETY: aligned plain data inside the image (`at` is one of the offsets
    // that planning proved), which stays mapped.
    unsafe { (title(at) as *const T).read_volatile() }
}

/// Whether a mission is on, or a mission's or a cutscene's atmosphere.
pub(super) fn story_has_the_weather(seen: &mut Seen) -> bool {
    if get::<u8>(ON_MISSION) != 0 {
        return true;
    }
    let manager: usize = get(PRESETS);
    // One that cannot be read counts as on: nothing is touched then.
    manager != 0 && seen.word(manager + 4) != Some(0)
}

/// The types that make up the picture's weather.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Types {
    pub table: usize,
    pub count: usize,
}

impl Types {
    pub const STRIDE: usize = 0x38;
    /// The first types are the base ones, which go by a name of their own.
    pub const BASE: usize = 17;
    /// A record's pointer to the name of its kind.
    pub const KIND: usize = 0x30;
    const MOST: usize = 512;

    /// The title's table, if it is there and looks like one.
    pub fn of_title(seen: &mut Seen) -> Option<Types> {
        Types::at(get(TYPES), get::<u32>(TYPE_COUNT) as usize, seen)
    }

    pub fn at(table: usize, count: usize, seen: &mut Seen) -> Option<Types> {
        (count > Types::BASE
            && count <= Types::MOST
            && table.is_multiple_of(8)
            && seen.has(table, count * Types::STRIDE, true))
        .then_some(Types { table, count })
    }

    /// The address of a type's record.
    pub fn record(&self, index: usize) -> Option<usize> {
        (index < self.count).then(|| self.table + index * Types::STRIDE)
    }

    /// The hash of the name of a type's kind (0: it has none).
    pub fn kind(&self, index: usize, seen: &mut Seen) -> Option<u32> {
        let record = self.record(index)?;
        // SAFETY: inside the table, which was looked at.
        let named = unsafe { ((record + Types::KIND) as *const usize).read_volatile() };
        match named {
            0 if index < Types::BASE => seen.word(record),
            0 => Some(0),
            _ => seen.word(named),
        }
    }
}

/// Memory of the title's that was looked at: committed, and open for what was
/// asked. Kept, so that a frame does not ask Windows; forgotten when the
/// pointers that lead there change ([`Seen::roots`]).
pub(super) struct Seen {
    parts: [Part; 16],
    next: usize,
    roots: [usize; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Part {
    from: usize,
    to: usize,
    writable: bool,
}

impl Part {
    const NONE: Part = Part {
        from: 0,
        to: 0,
        writable: false,
    };

    fn has(&self, at: usize, end: usize, write: bool) -> bool {
        self.from <= at && end <= self.to && (self.writable || !write)
    }
}

impl Seen {
    pub const fn new() -> Seen {
        Seen {
            parts: [Part::NONE; 16],
            next: 0,
            roots: [0; 3],
        }
    }

    /// Looks at the pointers that lead to the types and the presets: when one
    /// has changed (a load), what was seen counts no more.
    pub fn roots(&mut self) {
        let now = [
            get(TYPES),
            get::<u32>(TYPE_COUNT) as usize,
            get::<usize>(PRESETS),
        ];
        if now != self.roots {
            *self = Seen::new();
            self.roots = now;
        }
    }

    /// Whether `len` bytes at `at` can be read, and written if `write`.
    pub fn has(&mut self, at: usize, len: usize, write: bool) -> bool {
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        if at < 0x1_0000 || len == 0 {
            return false;
        }
        if self.parts.iter().any(|p| p.has(at, end, write)) {
            return true;
        }
        let Some(part) = part_at(at, end).filter(|p| p.has(at, end, write)) else {
            return false;
        };
        self.parts[self.next] = part;
        self.next = (self.next + 1) % self.parts.len();
        true
    }

    /// The aligned word at `at`, if it can be read.
    pub fn word(&mut self, at: usize) -> Option<u32> {
        (at.is_multiple_of(4) && self.has(at, 4, false)).then(|| {
            // SAFETY: aligned and readable.
            unsafe { (at as *const u32).read_volatile() }
        })
    }
}

/// The committed memory around `at`, up to `end` or further: as writable as
/// its least writable part.
#[cfg(windows)]
fn part_at(at: usize, end: usize) -> Option<Part> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS,
        PAGE_READWRITE, VirtualQuery,
    };
    let mut part: Option<Part> = None;
    let mut to = at;
    while to < end {
        // SAFETY: plain data, filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let found = unsafe { VirtualQuery(to as *const _, &mut m, size_of_val(&m)) } != 0;
        if !found
            || m.State != MEM_COMMIT
            || m.Protect == 0
            || m.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
        {
            return None;
        }
        let from = m.BaseAddress as usize;
        to = from + m.RegionSize;
        let writable = m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0;
        part = Some(Part {
            from: part.map_or(from, |p| p.from),
            to,
            writable: writable && part.is_none_or(|p| p.writable),
        });
    }
    part
}

/// The hooks run on Windows only.
#[cfg(not(windows))]
fn part_at(_: usize, _: usize) -> Option<Part> {
    None
}

#[cfg(test)]
mod tests {
    use super::super::super::plan::Image;
    use super::super::super::{HOOKS, Outcome, insn};
    use super::*;
    use std::cell::RefCell;

    /// Where the operand of the instruction `code` at `at` leads.
    fn named_by(at: usize, code: &[u8]) -> usize {
        let i = insn::decode(code).unwrap();
        assert_eq!(i.len, code.len(), "+{at:#x} is not one instruction");
        if let Some(to) = i.target(code, at as u64) {
            return to as usize;
        }
        let d = i.rip_disp.expect("no operand that names a place");
        let d = i32::from_le_bytes(code[d..d + 4].try_into().unwrap());
        (at + i.len).wrapping_add_signed(d as isize)
    }

    #[test]
    fn uses_name_their_places() {
        for (at, code, place) in USES
            .iter()
            .chain(weather::USES)
            .chain(rain::USES)
            .chain(season::USES)
            .chain(super::super::rain_range::USES)
        {
            assert_eq!(named_by(*at, code), *place, "+{at:#x}");
        }
    }

    #[test]
    fn each_part_runs_only_when_its_fix_is_in() {
        for (weather, rain, season, want) in [
            (true, true, true, "hold title rain lock season"),
            (true, true, false, "hold title rain lock"),
            (true, false, false, "hold title lock"),
            (false, true, false, "title rain"),
            (false, false, true, "title season"),
            (false, false, false, "title"),
        ] {
            let ran = RefCell::new(Vec::new());
            let run = |what| ran.borrow_mut().push(what);
            around(
                Parts {
                    weather,
                    rain,
                    season,
                },
                || run("hold"),
                || run("title"),
                || run("rain"),
                || run("lock"),
                || run("season"),
            );
            assert_eq!(ran.into_inner().join(" "), want);
        }
    }

    /// The title's file as it is mapped, if the variable names it.
    fn title_image() -> Option<(usize, Vec<u8>)> {
        let file = std::fs::read(std::env::var_os("VICTORY_TITLE_EXE")?).unwrap();
        let info = victory_pe::ImageInfo::parse(&file).unwrap();
        let mut bytes = vec![0u8; info.size_of_image as usize];
        for s in &info.sections {
            let Some(from) = info.rva_to_file_offset(s.rva) else {
                continue;
            };
            let raw = &file[from as usize..];
            let len = (s.virtual_size.min(s.file_size) as usize).min(raw.len());
            bytes[s.rva as usize..][..len].copy_from_slice(&raw[..len]);
        }
        Some((info.image_base as usize, bytes))
    }

    /// Each fix alone and all together get the detour, once in the title's
    /// code, and every byte that they expect is there.
    #[test]
    fn the_title_takes_each_fix_alone_and_all() {
        let Some((base, bytes)) = title_image() else {
            println!("VICTORY_TITLE_EXE is not set: nothing to check");
            return;
        };
        let arena_at = base - 0x100_0000;
        let plan_of = |names: &[&str]| {
            super::super::super::plan(Image::copy(base, &bytes), arena_at, &|h| {
                names.contains(&h.name).then(|| "1".to_owned())
            })
        };
        let mut written = Vec::new();
        for names in [
            &["weather"][..],
            &["rain"],
            &["weather", "rain"],
            &["season-sync"],
            &["weather", "rain", "season-sync"],
            &["rain-range"],
        ] {
            let (plan, outcomes) = plan_of(names);
            for (hook, outcome) in HOOKS.iter().zip(&outcomes) {
                let Outcome::Planned { edits, .. } = outcome else {
                    assert_eq!(*outcome, Outcome::NotAsked, "{}", hook.name);
                    continue;
                };
                let detours = plan.edits[edits.clone()].iter().filter(|e| e.at == UPDATE);
                let want = usize::from(hook.name != "rain-range");
                assert_eq!(detours.count(), want, "{} of {names:?}", hook.name);
            }
            let mut detours = plan.edits.iter().filter(|e| e.at == UPDATE);
            if let Some(first) = detours.next() {
                assert!(detours.all(|e| e == first), "{names:?}");
                // It goes to our update by way of the arena.
                let at = named_by(base + UPDATE, &first.new[..5]) - arena_at;
                let to = super::super::super::plan::far_jump(update as *const () as usize);
                assert_eq!(plan.arena[at..at + to.len()], to);
            }
            println!("{names:?}: {} edits", plan.edits.len());
            written.push(plan.edits.len());
        }
        // The weather's four calls, two rewrites and the detour; the detour.
        // The season has two more: the load and the clear.
        assert_eq!(written, [8, 1, 9, 3, 12, 3]);
    }

    /// Of the clock's flags only one was ever taken for "stands still", and
    /// that one says that a cheat was used. None may come back.
    #[test]
    fn the_cheat_flag_is_not_used() {
        const CHEATED: usize = 0x7F0_28B3;
        let uses = USES.iter().chain(weather::USES).chain(rain::USES);
        let uses = uses.chain(season::USES);
        assert!(uses.into_iter().all(|(.., place)| *place != CHEATED));
    }

    #[cfg(windows)]
    #[test]
    fn memory_is_looked_at_before_it_is_read() {
        let word = Box::new(77u32);
        let at = &raw const *word as usize;
        let mut seen = Seen::new();
        assert_eq!(seen.word(at), Some(77));
        assert!(seen.has(at, 4, true));
        for bad in [0, 8, at + 1, usize::MAX - 3] {
            assert_eq!(seen.word(bad), None, "{bad:#x}");
        }
        // Constants can be read, not written.
        static CONSTANT: [u32; 4] = [1, 2, 3, 4];
        let at = CONSTANT.as_ptr() as usize;
        assert!(seen.has(at, 16, false) && !seen.has(at, 16, true));
    }
}
