//! The walks of the arm's table step
//! ([`after_push_kept`](super::GuardTable::after_push_kept)), each on unless its
//! switch is `0`:
//!
//! - `VICTORY_MEM_ARM_WALK`: the entries of the pages it visits are found
//!   together, and asked for ahead of their use. The kept runs' pages are
//!   nearly all of the hot pages, and most have nothing to change: what the
//!   check of the kept runs read there makes the next submission's list too
//!   ([`KeptPage`]), which looked every hot page up again and cut its units into
//!   the same runs.
//! - `VICTORY_MEM_HOT_AGE_WIDE`: the hot units of a page are aged together
//!   ([`age_page`]), once a frame, in the frame's first release. One at a time
//!   each was two or three branches nothing can guess.
//! - `VICTORY_MEM_HOT_MERGE`: pages that turn hot are merged into the sorted hot
//!   pages, which were all sorted again whenever one did.
//!
//! All of it is under the table's lock, which the title's write faults take.
//! Each gives the same answer as the code it stands in for.

use std::sync::OnceLock;

use super::{HotRule, N, PageGuard};

/// Which of the walks a table takes (all of them, but for a switch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Walks {
    pub(crate) once: bool,
    pub(crate) wide: bool,
    pub(crate) merge: bool,
}

impl Walks {
    pub(super) fn from_env() -> Walks {
        static ON: OnceLock<Walks> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = |name| std::env::var(name).map_or(true, |v: String| v.trim() != "0");
            Walks {
                once: on("VICTORY_MEM_ARM_WALK"),
                wide: on("VICTORY_MEM_HOT_AGE_WIDE"),
                merge: on("VICTORY_MEM_HOT_MERGE"),
            }
        })
    }
}

/// How many pages ahead of its use an entry is asked for.
pub(super) const AHEAD: usize = 8;

/// A page of the kept runs, as the check of them left it.
#[derive(Clone, Copy)]
pub(super) struct KeptPage {
    /// Its runs' places in the kept list.
    pub(super) runs: (u32, u32),
    /// Its hot units, and of those the open ones.
    pub(super) hot: u16,
    pub(super) open: u16,
    /// Its kept runs are the open hot units' runs, exactly.
    pub(super) same: bool,
}

/// How many runs the units of `mask` make.
#[inline]
pub(super) fn runs_of(mask: u16) -> u32 {
    (mask & !(mask << 1)).count_ones()
}

const BIT: [u16; N] = {
    let mut b = [0; N];
    let mut u = 0;
    while u < N {
        b[u] = 1 << u;
        u += 1;
    }
    b
};

/// What [`age_page`] did.
pub(super) struct Aged {
    /// Units to arm for their re-check.
    pub(super) rearm: u16,
    /// Units that are not hot any more.
    pub(super) cooled: u16,
}

/// A frame's aging of a page's hot units, its history rolled to this frame.
/// `faulted`: the units that faulted since the last re-arm.
#[inline]
pub(super) fn age_page(g: &mut PageGuard, faulted: u16, rule: HotRule) -> Aged {
    // Re-armed for a re-check: hot still if it faulted since.
    let probed = g.hot & g.probe;
    let cooled = probed & !faulted;
    // Changed this frame, or found hot again: the whole countdown.
    let full = probed & faulted | g.hot & !probed & g.changed_frame;
    // The rest count down.
    let down = g.hot & !probed & !g.changed_frame;
    let mut due = 0u16;
    for u in 0..N {
        let was = g.age[u];
        // (One set under the other rule may be longer than this one's.)
        let less = was.min(rule.recheck).saturating_sub(rule.cool);
        let now = if down & BIT[u] != 0 { less } else { was };
        let now = if full & BIT[u] != 0 {
            rule.recheck
        } else {
            now
        };
        g.age[u] = now;
        due |= if now == 0 { BIT[u] } else { 0 };
    }
    let rearm = due & down;
    let mut started = probed | rearm;
    while started != 0 {
        g.streak[started.trailing_zeros() as usize] = 0;
        started &= started - 1;
    }
    g.hot &= !cooled;
    g.probe = g.probe & !probed | rearm;
    g.armed |= rearm;
    Aged { rearm, cooled }
}
