//! The frozen readers of the pages that the title can no longer reach
//! ([`super`]), by page, with a bit for each.
//!
//! A batch asks for the frozen pages under each range that it names. An ordered
//! map was walked from the first of those ranges to the last, or searched once
//! a range, and a drive has 3,000 frozen pages over the whole pool. The bits
//! say at once that a range has none.

use super::super::{BUFFER_SIZE, PAGE, PageMap};
use super::Readers;

/// Pages a word of bits: 4 MiB of the pool.
const WORD: usize = 64;

/// By pool offset of the page.
#[derive(Debug, Default, PartialEq)]
pub(in crate::mem::sparse) struct Frozen {
    at: PageMap<Readers>,
    /// Empty until the first page freezes.
    bits: Vec<u64>,
}

impl Frozen {
    #[cfg(test)]
    pub(in crate::mem::sparse) fn len(&self) -> usize {
        self.at.len()
    }

    pub(in crate::mem::sparse) fn contains_key(&self, off: &u64) -> bool {
        self.at.contains_key(off)
    }

    pub(in crate::mem::sparse) fn get(&self, off: &u64) -> Option<&Readers> {
        self.at.get(off)
    }

    pub(in crate::mem::sparse) fn get_mut(&mut self, off: &u64) -> Option<&mut Readers> {
        self.at.get_mut(off)
    }

    pub(in crate::mem::sparse) fn insert(&mut self, off: u64, r: Readers) {
        self.mark(off);
        self.at.insert(off, r);
    }

    /// The readers of the page at `off`: `r` if it is not frozen yet.
    pub(in crate::mem::sparse) fn or_insert(&mut self, off: u64, r: Readers) -> &mut Readers {
        self.mark(off);
        self.at.entry(off).or_insert(r)
    }

    pub(in crate::mem::sparse) fn remove(&mut self, off: &u64) {
        if self.at.remove(off).is_some() {
            let page = (off / PAGE) as usize;
            self.bits[page / WORD] &= !(1 << (page % WORD));
        }
    }

    fn mark(&mut self, off: u64) {
        debug_assert!(off % PAGE == 0 && off < BUFFER_SIZE);
        if self.bits.is_empty() {
            self.bits = vec![0; ((BUFFER_SIZE / PAGE) as usize).div_ceil(WORD)];
        }
        let page = (off / PAGE) as usize;
        self.bits[page / WORD] |= 1 << (page % WORD);
    }

    /// `f` for each frozen page in `[a, b)`, pool offsets on whole pages.
    pub(in crate::mem::sparse) fn each_in(
        &mut self,
        a: u64,
        b: u64,
        mut f: impl FnMut(&mut Readers),
    ) {
        let (p0, p1) = ((a / PAGE) as usize, (b / PAGE) as usize);
        if self.at.is_empty() || p0 >= p1 {
            return;
        }
        for w in p0 / WORD..=(p1 - 1) / WORD {
            let mut bits = self.bits.get(w).copied().unwrap_or(0);
            if bits == 0 {
                continue;
            }
            if w == p0 / WORD {
                bits &= u64::MAX << (p0 % WORD);
            }
            if w == (p1 - 1) / WORD {
                bits &= u64::MAX >> (WORD - 1 - (p1 - 1) % WORD);
            }
            while bits != 0 {
                let page = w * WORD + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if let Some(r) = self.at.get_mut(&(page as u64 * PAGE)) {
                    f(r);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pages found are those of an ordered map, ends of ranges inside a word
    /// and on its edges, the last page of the pool and removed pages included.
    #[test]
    fn vk_cpu_p99_the_bits_find_the_frozen_pages_of_a_range() {
        let last = BUFFER_SIZE / PAGE - 1;
        let mut f = Frozen::default();
        f.each_in(0, BUFFER_SIZE, |_| panic!("none"));
        let mut want = std::collections::BTreeSet::new();
        for (k, page) in [0u64, 1, 63, 64, 65, 127, 200, 6400, last]
            .iter()
            .enumerate()
        {
            f.insert(page * PAGE, Readers::default());
            f.or_insert(page * PAGE, Readers::default()).all[0] = page + 1;
            want.insert(*page);
            if k == 4 {
                f.remove(&(64 * PAGE));
                f.remove(&(64 * PAGE));
                want.remove(&64);
            }
        }
        assert_eq!(f.len(), want.len());
        let edges = [
            0u64,
            1,
            2,
            62,
            63,
            64,
            65,
            66,
            127,
            128,
            129,
            200,
            201,
            6400,
            last,
            last + 1,
        ];
        for a in edges {
            for b in edges {
                let mut got = Vec::new();
                f.each_in(a * PAGE, b * PAGE, |r| got.push(r.all[0] - 1));
                let of: Vec<u64> = want
                    .iter()
                    .copied()
                    .filter(|p| (a..b).contains(p))
                    .collect();
                assert_eq!(got, of, "{a}..{b}");
            }
        }
    }
}
