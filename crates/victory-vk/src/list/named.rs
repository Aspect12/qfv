//! The title ranges that a recording names (`VICTORY_VK_NAMED_PAGES`, on;
//! `=0`: every name goes into the list, as before).
//!
//! A draw names its arguments, its count, its index and vertex buffers and its
//! root views: several ranges of some bytes each, all others than those of the
//! draw before it, but in the same few pages. `Recorder::finish` rounds the names
//! to whole pages, sorts them and joins what overlaps. A list of some thousand
//! draws kept, grew and sorted ten thousand ranges to end with a hundred.
//!
//! Here a name whose pages the recording named already is left out when it is
//! made. Invariant: what `finish` makes of the names is the same. Only names of
//! at most [`SMALL`] bytes are looked at and remembered, which every
//! `strong_max` counts as exact, so the exact names are the same too.

use std::sync::OnceLock;

use victory_mem::{PAGE, Range};

/// The longest name that is remembered (the least `strong::strong_max` there is).
const SMALL: u64 = 1 << 20;

/// Pages remembered, by the low bits of their number.
const PLACES: usize = 1024;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_NAMED_PAGES").map_or(true, |v| v.trim() != "0"))
}

/// Pages that names in the list cover. (Default: none is ever left out.)
#[derive(Default)]
pub(super) struct NamedPages {
    /// Per place: `stamp << 32 | page`.
    seen: Vec<u64>,
    /// This recording's (0 is none's: a place not used yet).
    stamp: u32,
}

impl NamedPages {
    pub(super) fn new() -> NamedPages {
        NamedPages::with(on())
    }

    pub(super) fn with(on: bool) -> NamedPages {
        NamedPages {
            seen: vec![0; if on { PLACES } else { 0 }],
            stamp: 1,
        }
    }

    /// For another recording: no page is named.
    pub(super) fn renew(&mut self) {
        self.stamp = self.stamp.checked_add(1).unwrap_or_else(|| {
            self.seen.fill(0);
            1
        });
    }

    /// Puts `r` into `names` unless they cover its pages.
    #[inline]
    pub(super) fn push(&mut self, names: &mut Vec<Range>, r: Range) {
        if !self.seen.is_empty() && r.end > r.start && r.end - r.start <= SMALL {
            let (first, last) = (r.start / PAGE, (r.end - 1) / PAGE);
            // (Title addresses are below 2^47; a page past `u32` is not kept.)
            if last <= u64::from(u32::MAX) {
                let mut new = false;
                for page in first..=last {
                    let place = &mut self.seen[page as usize % PLACES];
                    let key = u64::from(self.stamp) << 32 | page;
                    if *place != key {
                        *place = key;
                        new = true;
                    }
                }
                if !new {
                    return;
                }
            }
        }
        super::push_unless_last(names, r);
    }
}

#[cfg(test)]
mod tests {
    use super::super::coalesce_pages;
    use super::*;
    use crate::mem::sparse::strong::narrow_unknown;

    fn next(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    /// What a list ends with is the same with the names left out: small ones and
    /// broad ones, across pages, empty, over each other and past the last place.
    #[test]
    fn vk_cpu_names_left_out_change_nothing_that_a_list_ends_with() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..200u64 {
            let (mut few, mut all) = (NamedPages::with(true), NamedPages::with(false));
            let (mut a, mut b) = (Vec::new(), Vec::new());
            // Dense, sparse, and at addresses whose pages share places.
            let span = [1u64 << 21, 1 << 28, 1 << 47][round as usize % 3];
            for _ in 0..600 {
                let at = next(&mut x) % span;
                let at = if x >> 60 & 1 == 0 {
                    at & !(PAGE - 1)
                } else {
                    at
                };
                let len = match next(&mut x) % 16 {
                    0 => 0,
                    1 => PAGE,
                    2 => next(&mut x) % (3 * PAGE),
                    3 => SMALL + next(&mut x) % 2,
                    4 => next(&mut x) % (1 << 25),
                    _ => 1 + next(&mut x) % 256,
                };
                few.push(&mut a, Range::new(at, len));
                all.push(&mut b, Range::new(at, len));
            }
            assert!(a.len() <= b.len());
            for max in [SMALL, 16 << 20, u64::MAX] {
                let end = |v: &[Range]| {
                    let mut named = v.to_vec();
                    let mut exact = narrow_unknown(&mut named, &[], max, u64::MAX);
                    exact.iter_mut().for_each(coalesce_pages);
                    coalesce_pages(&mut named);
                    (named, exact)
                };
                assert_eq!(end(&a), end(&b), "round {round}, max {max:#x}");
            }
        }
    }

    /// Prints what the names of a dense list cost: the pushes and the end.
    #[test]
    fn vk_cpu_bench_names_of_a_dense_list() {
        const DRAWS: u64 = 1500;
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        // A draw's arguments, an index and a vertex buffer, two constants.
        let draws: Vec<[Range; 5]> = (0..DRAWS)
            .map(|i| {
                let mut one = |base: u64, pages: u64, len: u64| {
                    let at = (base + next(&mut x) % (pages * PAGE)) & !255;
                    Range::new(at, len)
                };
                [
                    Range::new(0x10_0000_0000 + i * 20, 20),
                    one(0x20_0000_0000, 200, 6000),
                    one(0x30_0000_0000, 400, 9000),
                    one(0x40_0000_0000, 16, 256),
                    one(0x40_0100_0000, 16, 1024),
                ]
            })
            .collect();
        for on in [false, true] {
            let mut best = f64::MAX;
            let mut left = 0;
            for _ in 0..40 {
                let t = std::time::Instant::now();
                let (mut p, mut names) = (NamedPages::with(on), Vec::new());
                for r in draws.iter().flatten() {
                    p.push(&mut names, *r);
                }
                coalesce_pages(&mut names);
                best = best.min(t.elapsed().as_nanos() as f64 / DRAWS as f64);
                left = std::hint::black_box(names).len();
            }
            eprintln!("names left out: {on}: {best:.0} ns a draw ({left} ranges at the end)");
        }
    }
}
