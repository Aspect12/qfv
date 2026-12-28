//! The guard table's page map (`VICTORY_MEM_GUARD_SLAB`, on; `=0`: the hash
//! map of whole entries it was).
//!
//! **Why.** The table holds an entry of about 330 bytes for every guarded
//! page, and the entries lay in the hash map itself. Two things followed, both
//! under the table's one lock:
//! - A look-up is a chain of misses: the control bytes, the bucket's key, then
//!   the entry's own lines, wherever the bucket begins. The pre-judge
//!   ([`super::GuardTable::prejudge_hot_into`]) makes hundreds of them a
//!   release, and its look-up was among the hottest lines of the process (run
//!   2950).
//! - When the map grows it moves every entry: tens to hundreds of megabytes
//!   while the title's faults and the submit thread wait.
//!
//! **What.** The entries stay where they are put, in chunks of [`CHUNK`]
//! aligned to cache lines, and an array a section ([`Index`]) says which entry
//! is a page's: four bytes a page, so pages next to each other mostly share a
//! line of it. Growing allocates one chunk, and at times copies one section's
//! array. An entry given back is the next one handed out; chunks are kept, as
//! the hash map kept its buckets.

use super::PageGuard;
use crate::fxhash::SwitchHashMap as HashMap;
use crate::own::slots::DENSE_PAGES;
use crate::{PhysPage, SectionId};

/// Entries of one allocation (about 21 KiB).
const CHUNK: usize = 64;

/// `VICTORY_MEM_GUARD_SLAB` (default on), asked once a table.
fn slab_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_GUARD_SLAB").map_or(true, |v| v.trim() != "0"))
}

/// An entry on cache lines of its own: its first line has all the masks.
#[repr(align(64))]
struct Cell(PageGuard);

/// One section's pages.
#[derive(Default)]
struct Sect {
    /// By page: its entry, counted from 1 (0, or past the end: none).
    at: Vec<u32>,
    /// Pages with an entry.
    live: u32,
}

/// Which entry is a page's, counted from 1 (0: none).
#[derive(Default)]
struct Index {
    sections: HashMap<SectionId, Sect>,
    /// Pages at or past [`DENSE_PAGES`] (no section of xmem's is that large).
    far: HashMap<PhysPage, u32>,
}

impl Index {
    #[inline]
    fn get(&self, p: PhysPage) -> u32 {
        if p.page >= DENSE_PAGES {
            return self.far.get(&p).copied().unwrap_or(0);
        }
        (self.sections.get(&p.section)).map_or(0, |s| s.at.get(p.page as usize).map_or(0, |n| *n))
    }

    /// Appends [`get`](Index::get) of each page to `out`, with one look for a
    /// section's pages that come together.
    fn get_many(&self, pages: &[PhysPage], out: &mut Vec<u32>) {
        for run in pages.chunk_by(|a, b| a.section == b.section) {
            let at = self
                .sections
                .get(&run[0].section)
                .map_or(&[][..], |s| &s.at);
            out.extend(run.iter().map(|p| {
                if p.page >= DENSE_PAGES {
                    self.get(*p)
                } else {
                    at.get(p.page as usize).map_or(0, |n| *n)
                }
            }));
        }
    }

    /// The page, which had none, has entry `n`.
    fn insert(&mut self, p: PhysPage, n: u32) {
        if p.page >= DENSE_PAGES {
            self.far.insert(p, n);
            return;
        }
        let s = self.sections.entry(p.section).or_default();
        let i = p.page as usize;
        if i >= s.at.len() {
            s.at.resize((i + 1).next_power_of_two(), 0);
        }
        s.at[i] = n;
        s.live += 1;
    }

    /// The page's entry is its no more. Which it was.
    fn take(&mut self, p: PhysPage) -> u32 {
        if p.page >= DENSE_PAGES {
            return self.far.remove(&p).unwrap_or(0);
        }
        let Some(s) = self.sections.get_mut(&p.section) else {
            return 0;
        };
        let n = s.at.get_mut(p.page as usize).map_or(0, std::mem::take);
        if n != 0 {
            s.live -= 1;
            if s.live == 0 {
                self.sections.remove(&p.section);
            }
        }
        n
    }

    fn for_each(&self, mut f: impl FnMut(PhysPage, u32)) {
        for (&section, s) in &self.sections {
            for (page, &n) in s.at.iter().enumerate() {
                if n != 0 {
                    let page = page as u32;
                    f(PhysPage { section, page }, n);
                }
            }
        }
        self.far.iter().for_each(|(p, n)| f(*p, *n));
    }
}

/// Entries that do not move, and which one is whose.
#[derive(Default)]
pub(super) struct Slab {
    index: Index,
    /// Each made with room for [`CHUNK`] entries and never past it, so none
    /// moves. All but the last are full.
    chunks: Vec<Vec<Cell>>,
    /// Entries given back, counted from 0.
    free: Vec<u32>,
}

impl Slab {
    /// Entries ever handed out.
    #[cfg(test)]
    fn used(&self) -> usize {
        self.chunks.iter().map(Vec::len).sum()
    }

    fn cell(&self, at: u32) -> &PageGuard {
        &self.chunks[at as usize / CHUNK][at as usize % CHUNK].0
    }

    fn cell_mut(&mut self, at: u32) -> &mut PageGuard {
        &mut self.chunks[at as usize / CHUNK][at as usize % CHUNK].0
    }

    /// The entry [`entries`](Slab::entries) gave the number `n` for.
    #[inline]
    pub(super) fn entry(&mut self, n: u32) -> Option<&mut PageGuard> {
        Some(self.cell_mut(n.checked_sub(1)?))
    }

    /// Appends the number of each page's entry to `out` (0: none). They hold
    /// until an entry is added or removed.
    pub(super) fn entries(&self, pages: &[PhysPage], out: &mut Vec<u32>) {
        self.index.get_many(pages, out);
    }

    /// Asks for the lines of entry `n` that the pre-judge reads.
    #[inline]
    pub(super) fn prefetch(&self, n: u32) {
        #[cfg(target_arch = "x86_64")]
        if let Some(at) = n.checked_sub(1) {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let p = std::ptr::from_ref(self.cell(at)).cast::<i8>();
            for line in 0..super::JUDGED_LINES {
                // SAFETY: a prefetch is a hint: it reads nothing
                // architecturally and never faults.
                #[allow(unused_unsafe)]
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(64 * line));
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = n;
    }

    /// Asks for all of entry `n`.
    #[inline]
    pub(super) fn prefetch_all(&self, n: u32) {
        if let Some(at) = n.checked_sub(1) {
            super::prefetch_guard(self.cell(at));
        }
    }

    /// An entry for `g`, counted from 0.
    fn put(&mut self, g: PageGuard) -> u32 {
        if let Some(at) = self.free.pop() {
            *self.cell_mut(at) = g;
            return at;
        }
        if self.chunks.last().is_none_or(|c| c.len() == CHUNK) {
            self.chunks.push(Vec::with_capacity(CHUNK));
        }
        let full = (self.chunks.len() - 1) * CHUNK;
        let last = self.chunks.last_mut().expect("just made");
        last.push(Cell(g));
        (full + last.len() - 1) as u32
    }
}

/// The guarded pages' entries.
pub(super) enum GuardMap {
    Slab(Slab),
    Hash(HashMap<PhysPage, PageGuard>),
}

impl Default for GuardMap {
    fn default() -> Self {
        GuardMap::new(slab_on())
    }
}

impl GuardMap {
    pub(super) fn new(slab: bool) -> GuardMap {
        if slab {
            GuardMap::Slab(Slab::default())
        } else {
            GuardMap::Hash(HashMap::default())
        }
    }

    /// Pages with an entry.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        match self {
            GuardMap::Slab(s) => s.used() - s.free.len(),
            GuardMap::Hash(m) => m.len(),
        }
    }

    #[inline]
    pub(super) fn get(&self, p: &PhysPage) -> Option<&PageGuard> {
        match self {
            GuardMap::Slab(s) => Some(s.cell(s.index.get(*p).checked_sub(1)?)),
            GuardMap::Hash(m) => m.get(p),
        }
    }

    #[inline]
    pub(super) fn get_mut(&mut self, p: &PhysPage) -> Option<&mut PageGuard> {
        match self {
            GuardMap::Slab(s) => {
                let n = s.index.get(*p);
                s.entry(n)
            }
            GuardMap::Hash(m) => m.get_mut(p),
        }
    }

    /// The page's entry; `new`'s if it has none.
    #[inline]
    pub(super) fn get_or_insert_with(
        &mut self,
        p: PhysPage,
        new: impl FnOnce() -> PageGuard,
    ) -> &mut PageGuard {
        match self {
            GuardMap::Slab(s) => {
                let at = match s.index.get(p).checked_sub(1) {
                    Some(at) => at,
                    None => {
                        let at = s.put(new());
                        s.index.insert(p, at + 1);
                        at
                    }
                };
                s.cell_mut(at)
            }
            GuardMap::Hash(m) => m.entry(p).or_insert_with(new),
        }
    }

    pub(super) fn remove(&mut self, p: &PhysPage) -> Option<PageGuard> {
        match self {
            GuardMap::Slab(s) => {
                let at = s.index.take(*p).checked_sub(1)?;
                s.free.push(at);
                Some(std::mem::replace(s.cell_mut(at), PageGuard::new(0)))
            }
            GuardMap::Hash(m) => m.remove(p),
        }
    }

    /// Every page and its entry, in no order.
    pub(super) fn for_each(&self, mut f: impl FnMut(PhysPage, &PageGuard)) {
        match self {
            GuardMap::Slab(s) => s.index.for_each(|p, n| f(p, s.cell(n - 1))),
            GuardMap::Hash(m) => m.iter().for_each(|(p, g)| f(*p, g)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SectionId;
    use std::collections::BTreeMap;

    /// Entries added, changed and removed at random: both forms are the map
    /// they stand for, and no page ever sees another's entry.
    #[test]
    fn guard_map_is_a_map_in_both_forms() {
        for slab in [true, false] {
            let mut m = GuardMap::new(slab);
            let mut want: BTreeMap<PhysPage, u64> = BTreeMap::new();
            let mut x = 0x9e37_79b9_7f4a_7c15u64;
            let mut rnd = |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % n
            };
            for step in 1..30_000u64 {
                let p = PhysPage {
                    section: SectionId(rnd(3) as u32 + 1),
                    page: rnd(400) as u32 + if rnd(9) == 0 { DENSE_PAGES } else { 0 },
                };
                if rnd(3) == 0 {
                    assert_eq!(m.remove(&p).map(|g| g.hashes[0]), want.remove(&p));
                } else {
                    let g = m.get_or_insert_with(p, || PageGuard::new(step));
                    assert_eq!(want.contains_key(&p), g.hashes[0] != 0);
                    g.hashes[0] = step;
                    want.insert(p, step);
                }
                assert_eq!(m.get(&p).map(|g| g.hashes[0]), want.get(&p).copied());
                assert_eq!(m.get_mut(&p).is_some(), want.contains_key(&p));
            }
            assert_eq!(m.len(), want.len());
            let mut all = BTreeMap::new();
            m.for_each(|p, g| assert!(all.insert(p, g.hashes[0]).is_none()));
            assert_eq!(all, want);
            if let GuardMap::Slab(s) = &m {
                assert!(s.used() <= 2400, "given back entries are used again");
            }
        }
    }
}
