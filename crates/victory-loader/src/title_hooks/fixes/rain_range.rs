//! A map of heights read with the next frame's range.
//!
//! In rain the title draws the depth of the scene from above. A later pass
//! makes a map of heights from it, `top + depth * (bottom - top)`, which the
//! ground fog and the wetness read. The phase of that drawing keeps its view,
//! the top and the bottom together. When a frame goes over to the renderer the
//! view is copied, but not the top and the bottom: the pass reads those from
//! the phase, where the next frame may have put its own. Then every height is
//! wrong for a frame, and the fog on the ground jumps.
//!
//! The two are now copied right after the view, and the pass's two reads go to
//! the copy. Before the first copy they get the title's phase.
//!
//! Ported from PengVIn 868b0c8 (`crates/pengvin-game/src/rainrange.rs`) and
//! LarpCity's larp 507b0b8b (`crates/larp-hle/src/rainrange.rs`), both
//! GPL-3.0-or-later; PengVIn's is from VODKA v0.9.0-rc.4 (GPL-3.0-or-later).

use std::sync::atomic::{
    AtomicBool, AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

use super::super::{Class, Draft, Hook, Refused, title};
use super::weather_update::{Use, named};

pub static HOOK: Hook = Hook {
    name: "rain-range",
    switch: "VICTORY_FIX_RAIN_RANGE",
    class: Class::Fix,
    what: "the rain's height map keeps its own frame's range",
    plan,
    live: None,
    report: Some(report),
};

/// `prepare(phase) -> u8`, which copies the view: push rsi ; push rdi ; sub
/// rsp, 38h.
const PREPARE: usize = 0x200_E050;
const PREPARE_ENTRY: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x38];
/// In it: the view at `phase + 20h` goes to `phase + 7C0h`.
const COPIES: usize = 0x200_E0BB;
const COPIES_CODE: [u8; 13] = [
    0x48, 0x81, 0xC6, 0xC0, 0x07, 0x00, 0x00, // add rsi, 7C0h
    0x41, 0xB8, 0x30, 0x07, 0x00, 0x00, // mov r8d, 730h
];

/// `phase()`, and the pass's two calls of it, each with the read behind it.
const PHASE: usize = 0x11A_9430;
const READS: [(usize, [u8; 5], [u8; 8]); 2] = [
    (
        0x359_DEFD,
        [0xE8, 0x2E, 0xB5, 0xC0, 0xFD],
        [0xC5, 0xFA, 0x10, 0x80, 0x50, 0x0F, 0x00, 0x00], // vmovss xmm0, [rax+F50h]
    ),
    (
        0x359_DF10,
        [0xE8, 0x1B, 0xB5, 0xC0, 0xFD],
        [0xC5, 0xFA, 0x10, 0x80, 0x54, 0x0F, 0x00, 0x00], // vmovss xmm0, [rax+F54h]
    ),
];
/// Where a phase has the top, with the bottom behind it.
const TOP: usize = 0xF50;

pub(super) const USES: &[Use] = &[
    (READS[0].0, &READS[0].1, PHASE),
    (READS[1].0, &READS[1].1, PHASE),
];

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static RANGE: Range = Range::new();
/// Reads whose range had changed in the phase by then.
static MOVED: AtomicU64 = AtomicU64::new(0);

fn plan(d: &mut Draft, _: &str) -> Result<String, Refused> {
    named(d, "rain's phase", USES)?;
    d.relies_on("rain's view copied", COPIES, &COPIES_CODE)?;
    for (at, call, read) in READS {
        d.relies_on("rain's range read", at + call.len(), &read)?;
        d.retarget("rain's range", at, call, phase as *const () as usize)?;
    }
    let hook = prepare as *const () as usize;
    let original = d.detour("rain's view", PREPARE, &PREPARE_ENTRY, hook)?;
    ORIGINAL.store(original, Relaxed);
    Ok("the range is copied with the view".into())
}

fn report() -> String {
    format!(
        "{} reads would have had another frame's range",
        MOVED.load(Relaxed)
    )
}

/// The top and the bottom at the last copy, as they lie in a phase: one word,
/// so that they are always of the same frame.
struct Range {
    pair: AtomicU64,
    there: AtomicBool,
}

impl Range {
    const fn new() -> Range {
        Range {
            pair: AtomicU64::new(0),
            there: AtomicBool::new(false),
        }
    }

    fn copy(&self, pair: u64) {
        self.pair.store(pair, Relaxed);
        self.there.store(true, Release);
    }

    /// What stands for the phase in a read of its range.
    fn phase(&self, title_s: usize) -> usize {
        match self.there.load(Acquire) {
            true => (self.pair.as_ptr() as usize).wrapping_sub(TOP),
            false => title_s,
        }
    }
}

/// The range in a phase; none without one.
fn range_in(phase: usize) -> Option<u64> {
    // SAFETY: a phase of the title's, which stays for as long as it runs.
    (phase != 0).then(|| unsafe { ((phase + TOP) as *const u64).read_unaligned() })
}

extern "win64" fn prepare(phase: usize) -> u64 {
    // SAFETY: the title's function, moved by the plan; no title code runs
    // before the plan is made.
    let done = unsafe {
        let original: extern "win64" fn(usize) -> u64 = std::mem::transmute(ORIGINAL.load(Relaxed));
        original(phase)
    };
    if let Some(pair) = range_in(phase) {
        RANGE.copy(pair);
    }
    done
}

extern "win64" fn phase() -> usize {
    // SAFETY: the function that the title calls here.
    let title_s = unsafe {
        let phase: extern "win64" fn() -> usize = std::mem::transmute(title(PHASE));
        phase()
    };
    let ours = RANGE.phase(title_s);
    if ours != title_s && range_in(title_s).is_some_and(|now| now != RANGE.pair.load(Relaxed)) {
        MOVED.fetch_add(1, Relaxed);
    }
    ours
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_gets_the_copy_once_there_is_one() {
        #[repr(C)]
        struct Phase([u8; TOP], [f32; 2]);
        let read = |phase: usize| {
            // SAFETY: what the pass reads, from a phase or a copy.
            unsafe { ((phase.wrapping_add(TOP)) as *const [f32; 2]).read_volatile() }
        };
        let range = Range::new();
        let mut p = Phase([0; TOP], [300.0, -20.0]);
        let at = &raw mut p as usize;
        assert_eq!(read(range.phase(at)), [300.0, -20.0]);
        range.copy(range_in(at).unwrap());
        // The next frame's.
        // SAFETY: a field of `p`.
        unsafe { (&raw mut p.1).write_volatile([310.0, -10.0]) };
        assert_eq!(read(at), [310.0, -10.0]);
        assert_eq!(read(range.phase(at)), [300.0, -20.0]);
        assert_eq!(range_in(0), None);
    }
}
