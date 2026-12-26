//! What the exact names of 1 to 16 MiB are that remaps wait for: views of which
//! kind, and how long each was as the title named it. (`srv_unk`: a root SRV in
//! no buffer that we know, whose length is our guess. It shows here only with
//! `VICTORY_VK_SPARSE_SRV_UNKNOWN_BROAD=0`: else all but its start is broad.)
//!
//! The recorder joins a list's names before the pool sees them, so a span of
//! 5 MiB may be one view or eighty small ones. This keeps the names of the last
//! 10 s that are longer than 1 MiB as they came. A name seen before costs one
//! relaxed load, and a short one a compare. The table is looked through only for
//! a remap that waits (about a hundred a second in a drive).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_mem::{PAGE, Range};

const MIB: u64 = 1 << 20;
/// The names kept: longer than the one, and not longer than the other.
const FROM: u64 = MIB;
const TO: u64 = 16 * MIB;

const KINDS: [&str; 10] = [
    "srv", "uav", "cbv", "vb", "ib", "args", "rt", "copy", "srv_unk", "other",
];
const OTHER: usize = KINDS.len() - 1;
const SIZES: [&str; 3] = ["1-4m", "4-8m", "8-16m"];

fn kind_of(site: &str) -> usize {
    match site {
        "vertex" => 3,
        "index" => 4,
        super::UNKNOWN_SRV => 8,
        _ if site.starts_with("root-srv") => 0,
        _ if site.contains("uav") => 1,
        _ if site.contains("cbv") => 2,
        _ if site.starts_with("indirect") => 5,
        _ if site.starts_with("rt") => 6,
        _ if site.starts_with("copy") || site == "tex-upload" => 7,
        _ => OTHER,
    }
}

fn size_of(len: u64) -> usize {
    match len {
        l if l <= 4 * MIB => 0,
        l if l <= 8 * MIB => 1,
        _ => 2,
    }
}

const SLOTS: usize = 1024;

/// `first page << 16 | pages << 4 | kind`; 0: free.
pub(super) struct Seen([AtomicU64; SLOTS]);

impl Seen {
    pub(super) const fn new() -> Seen {
        Seen([const { AtomicU64::new(0) }; SLOTS])
    }

    pub(super) fn note(&self, r: Range, site: &str) {
        let len = r.end.saturating_sub(r.start);
        if len <= FROM || len > TO {
            return;
        }
        let (first, end) = (r.start / PAGE, r.end.div_ceil(PAGE));
        if first >> 48 != 0 {
            return;
        }
        let word = first << 16 | (end - first) << 4 | kind_of(site) as u64;
        let at = word.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54;
        let slot = &self.0[at as usize];
        if slot.load(Relaxed) != word {
            slot.store(word, Relaxed);
        }
    }

    /// The names that hold title address `va`, by kind and size, each pair once.
    fn over(&self, va: u64) -> [[bool; SIZES.len()]; KINDS.len()] {
        let page = va / PAGE;
        let mut out = [[false; SIZES.len()]; KINDS.len()];
        for slot in &self.0 {
            let w = slot.load(Relaxed);
            let (first, pages, kind) = (w >> 16, w >> 4 & 0xfff, (w & 15) as usize);
            if page >= first && page < first + pages {
                // (A range that is not on whole pages has one more.)
                out[kind.min(OTHER)][size_of((pages - 1) * PAGE)] = true;
            }
        }
        out
    }

    fn clear(&self) {
        self.0.iter().for_each(|s| s.store(0, Relaxed));
    }
}

static SEEN: Seen = Seen::new();
static BY: [[AtomicU64; SIZES.len()]; KINDS.len()] =
    [const { [const { AtomicU64::new(0) }; SIZES.len()] }; KINDS.len()];
/// Pages in no such name: many short ones in a row.
static JOINED: AtomicU64 = AtomicU64::new(0);

/// A list names title range `r` at `site` ([`crate::list::Recorder::note_named_as`]).
#[inline]
pub(crate) fn note(r: Range, site: &'static str) {
    if r.end.saturating_sub(r.start) > FROM {
        SEEN.note(r, site);
    }
}

/// A remap waits for a name of 1 to 16 MiB (joined) that holds `va`.
pub(super) fn count(va: u64) {
    let hits = SEEN.over(va);
    let mut any = false;
    for (c, hit) in BY.iter().flatten().zip(hits.iter().flatten()) {
        if *hit {
            c.fetch_add(1, Relaxed);
            any = true;
        }
    }
    JOINED.fetch_add(u64::from(!any), Relaxed);
}

/// `srv:1-4m=12 uav:4-8m=3 joined=5`. A page that several names hold counts for
/// each, so the numbers may add up to more than the waits.
pub(super) fn take_report() -> String {
    SEEN.clear();
    let mut out = String::new();
    for (kind, row) in KINDS.iter().zip(&BY) {
        for (size, c) in SIZES.iter().zip(row) {
            let n = c.swap(0, Relaxed);
            if n != 0 {
                out += &format!("{kind}:{size}={n} ");
            }
        }
    }
    out + &format!("joined={}", JOINED.swap(0, Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_a_page_is_told_the_names_over_it() {
        let seen = Seen::new();
        let base = 0x12_3400_0000;
        let name = |at: u64, len: u64, site| seen.note(Range::new(base + at, len), site);
        name(0, 2 * MIB, "root-srv");
        name(0, 2 * MIB, "root-srv");
        name(MIB, 6 * MIB, "root-uav-unknown");
        name(16, 16 * MIB, "vertex");
        // Too short, too long.
        name(0, MIB, "index");
        name(0, 16 * MIB + 1, "copy-src");
        let at = |va: u64| -> Vec<(&str, &str)> {
            let hits = seen.over(base + va);
            (0..KINDS.len() * SIZES.len())
                .map(|i| (i / SIZES.len(), i % SIZES.len()))
                .filter(|&(k, s)| hits[k][s])
                .map(|(k, s)| (KINDS[k], SIZES[s]))
                .collect()
        };
        assert_eq!(at(0), [("srv", "1-4m"), ("vb", "8-16m")]);
        assert_eq!(
            at(2 * MIB - 1),
            [("srv", "1-4m"), ("uav", "4-8m"), ("vb", "8-16m")]
        );
        assert_eq!(at(7 * MIB), [("vb", "8-16m")]);
        assert_eq!(at(17 * MIB), []);
        seen.clear();
        assert_eq!(at(0), []);
    }

    #[test]
    fn vk_cpu_every_naming_site_has_its_kind() {
        for (site, kind) in [
            ("root-srv", "srv"),
            ("root-srv-unknown", "srv_unk"),
            ("root-uav", "uav"),
            ("table-uav", "uav"),
            ("root-cbv", "cbv"),
            ("vertex", "vb"),
            ("index", "ib"),
            ("indirect-count", "args"),
            ("rt-build", "rt"),
            ("tex-upload", "copy"),
            ("root-window", "other"),
        ] {
            assert_eq!(KINDS[kind_of(site)], kind, "{site}");
        }
    }
}
