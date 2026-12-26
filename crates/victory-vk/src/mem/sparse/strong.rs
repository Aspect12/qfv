//! Which strong names say that a list reads a page, and which only that it
//! could.
//!
//! A root view has no size. The frontend names it to the end of its title
//! buffer, or of its home if no buffer is known there: up to GiBs, by nearly
//! every list. As strong names those gave every page under them the newest
//! batch as an exact reader, so `VICTORY_VK_SPARSE_REMAP_EXACT_WAIT` (see
//! [`hold`](super::hold)) saved 71 of 1,250 waits in run 2891: a page that the
//! title had replaced waited for a view that never read it.
//!
//! So a name of more than `VICTORY_VK_SPARSE_STRONG_MAX_MB` (16; `=0`: no
//! limit) is **broad**: for a page that the title took away or replaced it
//! counts like a weak name. It is judged by the range as the list named it, not
//! after ranges were joined: many small ones in a row stay exact, and so does a
//! page that a small range names inside a broad one.
//!
//! **A root SRV in no buffer that we know** is named to the end of its 4 MiB
//! cell, which is a guess of ours and no length of the title's. In run 2900 80 %
//! of the waits left were for names of 1 to 4 MiB, nearly all root SRVs. So only
//! its first `VICTORY_VK_SPARSE_SRV_UNKNOWN_EXACT_KB` (64) are exact, and the
//! rest is broad (`VICTORY_VK_SPARSE_SRV_UNKNOWN_BROAD`, on; `=0` off). A view
//! whose buffer is known keeps its length.
//!
//! For all else a broad name is as strong as before: its pages are backed,
//! pushed and claimed, the release that names a new page waits for its bind,
//! and a page that the title still has waits for its broad readers. The old
//! backing is freed at an epoch that covers every value handed to both queues,
//! as for weak names.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_mem::Range;

pub(crate) mod kinds;

/// `VICTORY_VK_SPARSE_STRONG_MAX_MB` in bytes (module notes).
pub fn strong_max() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        parse_max(
            std::env::var("VICTORY_VK_SPARSE_STRONG_MAX_MB")
                .ok()
                .as_deref(),
        )
    })
}

fn parse_max(v: Option<&str>) -> u64 {
    let mb = match v.map(str::trim) {
        Some("off") => 0,
        v => v.and_then(|v| v.parse::<u64>().ok()).unwrap_or(16),
    };
    if mb == 0 {
        u64::MAX
    } else {
        mb.saturating_mul(1 << 20)
    }
}

/// The ranges of `named` (as a list named them) that are not broad, or `None`
/// if none is.
pub(crate) fn narrow(named: &[Range], max: u64) -> Option<Vec<Range>> {
    let len = |r: &Range| r.end.saturating_sub(r.start);
    let widest = named.iter().map(len).max().filter(|&l| l > max)?;
    BROAD_MAX.fetch_max(widest, Relaxed);
    Some(named.iter().copied().filter(|r| len(r) <= max).collect())
}

/// The site at which the frontend names a root SRV that is in no known buffer.
pub(crate) const UNKNOWN_SRV: &str = "root-srv-unknown";

/// The bytes at the start of an [`UNKNOWN_SRV`] name that are exact, or `None`
/// if it is a name like any other (module notes).
pub(crate) fn unknown_exact() -> Option<u64> {
    static N: OnceLock<Option<u64>> = OnceLock::new();
    *N.get_or_init(|| {
        let var = |name| std::env::var(name).ok();
        parse_unknown(
            var("VICTORY_VK_SPARSE_SRV_UNKNOWN_BROAD").as_deref(),
            var("VICTORY_VK_SPARSE_SRV_UNKNOWN_EXACT_KB").as_deref(),
        )
    })
}

fn parse_unknown(broad: Option<&str>, kb: Option<&str>) -> Option<u64> {
    let on = !matches!(broad.map(str::trim), Some("0" | "off"));
    let kb = kb.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64);
    on.then(|| kb.saturating_mul(1 << 10))
}

/// [`narrow`] of `named` and of the starts of `unknown`, the [`UNKNOWN_SRV`]
/// names, which are put behind `named`: whole, they are strong names.
pub(crate) fn narrow_unknown(
    named: &mut Vec<Range>,
    unknown: &[Range],
    max: u64,
    exact: u64,
) -> Option<Vec<Range>> {
    let len = |r: &Range| r.end.saturating_sub(r.start);
    let known = narrow(named, max);
    let out = if unknown.iter().any(|r| len(r) > exact) {
        let mut some = known.unwrap_or_else(|| named.clone());
        let starts = unknown.iter().map(|r| Range {
            start: r.start,
            end: r.end.min(r.start.saturating_add(exact)),
        });
        some.extend(starts.filter(|r| r.end > r.start));
        Some(some)
    } else {
        known.map(|mut some| {
            some.extend_from_slice(unknown);
            some
        })
    };
    named.extend_from_slice(unknown);
    out
}

/// Batches whose names [`Log`] keeps.
const KEPT: usize = 32;

/// The exact names of the last batches, to say on the 10 s line what a remap
/// waited for.
#[derive(Default)]
pub(super) struct Log(VecDeque<(usize, u64, Vec<(u64, u64)>)>);

impl Log {
    /// Queue `q`'s batch `v` names `spans` (pool offsets, sorted, disjoint).
    pub(super) fn note(&mut self, q: usize, v: u64, spans: &[(u64, u64)]) {
        let mut buf = if self.0.len() >= KEPT {
            self.0.pop_front().map(|b| b.2).unwrap_or_default()
        } else {
            Vec::new()
        };
        buf.clear();
        buf.extend_from_slice(spans);
        self.0.push_back((q, v, buf));
    }

    /// What made queue `q`'s batch `v` an exact reader of the page at `off`:
    /// an index into [`BY`].
    pub(super) fn who(&self, q: usize, v: u64, off: u64) -> usize {
        let Some((_, _, spans)) = self.0.iter().rev().find(|b| (b.0, b.1) == (q, v)) else {
            return LOST;
        };
        let i = spans.partition_point(|s| s.0 <= off);
        match i.checked_sub(1).map(|i| spans[i]).filter(|s| off < s.1) {
            None => 0,
            Some((a, b)) if b - a <= 1 << 20 => 1,
            Some((a, b)) if b - a <= 4 << 20 => 2,
            Some((a, b)) if b - a <= 8 << 20 => 3,
            Some((a, b)) if b - a <= 16 << 20 => 4,
            Some(_) => 5,
        }
    }
}

/// `[our own copies, names of up to 1 MiB, 4, 8 and 16, of more (all of them
/// joined ranges), a batch no longer kept]`.
static BY: [AtomicU64; LOST + 1] = [const { AtomicU64::new(0) }; LOST + 1];
const LOST: usize = 6;
/// Flushes that would have waited (longer) for a broad name.
static SAVED: AtomicU64 = AtomicU64::new(0);
/// The widest broad name.
static BROAD_MAX: AtomicU64 = AtomicU64::new(0);

/// A remap waits for what [`Log::who`] said of the page at `off`.
pub(super) fn count_by(who: usize, off: u64) {
    BY[who].fetch_add(1, Relaxed);
    if (2..=4).contains(&who) {
        kinds::count(super::POOL_BASE + off);
    }
}

pub(super) fn count_saved() {
    SAVED.fetch_add(1, Relaxed);
}

/// The part of the 10 s line's `h30_sparse=` that says what the `strong=`
/// flushes waited for.
pub(super) fn take_report() -> String {
    let s: [u64; LOST + 1] = std::array::from_fn(|i| BY[i].swap(0, Relaxed));
    let max = strong_max();
    format!(
        "strong_by=[ours={} buf<=1m={} buf1-4m={} buf4-8m={} buf8-16m={} buf>16m={} other={}] \
         strong_kinds=[{}] \
         broad[max_mb={} srv_unknown_kb={} saved={} widest_mb={}]",
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5],
        s[LOST],
        kinds::take_report(),
        if max == u64::MAX { 0 } else { max >> 20 },
        unknown_exact().map_or("off".to_string(), |b| (b >> 10).to_string()),
        SAVED.swap(0, Relaxed),
        BROAD_MAX.swap(0, Relaxed) >> 20,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_a_name_is_broad_by_its_own_length() {
        assert_eq!(parse_max(None), 16 << 20);
        assert_eq!(parse_max(Some(" 32 ")), 32 << 20);
        assert_eq!(
            (parse_max(Some("0")), parse_max(Some("off"))),
            (u64::MAX, u64::MAX)
        );
        // Small ones in a row, whatever they add up to.
        let row: Vec<Range> = (0..64).map(|i| Range::new(i << 20, 1 << 20)).collect();
        assert_eq!(narrow(&row, 16 << 20), None);
        let mut named = row.clone();
        named.push(Range::new(0, (16 << 20) + 1));
        assert_eq!(narrow(&named, 16 << 20), Some(row));
        assert_eq!(narrow(&named, u64::MAX), None);
    }

    #[test]
    fn vk_cpu_p99_only_the_start_of_an_unknown_srv_is_exact() {
        assert_eq!(parse_unknown(None, None), Some(64 << 10));
        assert_eq!(parse_unknown(Some("1"), Some(" 128 ")), Some(128 << 10));
        assert_eq!(parse_unknown(Some(" 0"), Some("128")), None);
        const KB: u64 = 1 << 10;
        const MB: u64 = 1 << 20;
        let split = |named: &[Range], unknown: &[Range], exact| {
            let mut all = named.to_vec();
            let some = narrow_unknown(&mut all, unknown, 16 * MB, exact);
            // Every name is still a strong one, whole.
            assert_eq!(all, [named, unknown].concat());
            some
        };
        let known = Range::new(8 * MB, 16 * MB);
        let guess = Range::new(MB + 0x340, 3 * MB - 0x340);
        let start = Range::new(MB + 0x340, 64 * KB);
        assert_eq!(split(&[known], &[guess], 64 * KB), Some(vec![known, start]));
        assert_eq!(split(&[], &[guess], 0), Some(vec![]));
        // A short one is exact whole.
        let short = Range::new(4 * MB - 0x100, 0x100);
        assert_eq!(split(&[known], &[short], 64 * KB), None);
        let wide = Range::new(0, 17 * MB);
        assert_eq!(
            split(&[wide, known], &[short], 64 * KB),
            Some(vec![known, short])
        );
        assert_eq!(split(&[wide], &[guess], 64 * KB), Some(vec![start]));
        assert_eq!(split(&[known], &[], 64 * KB), None);
        // The same range, known elsewhere in the list: exact.
        assert_eq!(split(&[guess], &[guess], 64 * KB), Some(vec![guess, start]));
    }

    #[test]
    fn vk_cpu_the_log_says_what_named_a_page() {
        let mut l = Log::default();
        l.note(
            0,
            7,
            &[
                (0, 1 << 20),
                (4 << 20, 8 << 20),
                (9 << 20, 14 << 20),
                (15 << 20, 31 << 20),
                (32 << 20, 64 << 20),
            ],
        );
        let at = |mb: u64| l.who(0, 7, mb << 20);
        assert_eq!([at(0), at(2), at(5), at(40), at(80)], [1, 0, 2, 5, 0]);
        assert_eq!([at(9), at(30)], [3, 4]);
        assert_eq!((l.who(1, 7, 0), l.who(0, 6, 0)), (LOST, LOST));
        for v in 8..8 + KEPT as u64 {
            l.note(0, v, &[]);
        }
        assert_eq!(l.0.len(), KEPT);
        assert_eq!((l.who(0, 7, 0), l.who(0, 8, 0)), (LOST, 0));
    }
}
