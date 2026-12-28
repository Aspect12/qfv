//! Which entry of the view table holds a view (`VICTORY_VIEW_INDEX_HASH`, on;
//! `=0`: a tree of the views themselves, as before; looked at once).
//!
//! Every change of a streamed texture's levels brings views no entry holds yet,
//! and each took the table's write lock for a tree walk of some sixteen compares
//! of 124 bytes and an insert that moves half a node of them. Here a view is
//! found by its hash; views of one hash hang on a chain, and the views
//! themselves are read from the table's list, so a find is as exact as the
//! tree's.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use super::*;

/// The key is a hash already.
#[derive(Default)]
struct AsIs(u64);

impl Hasher for AsIs {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("the keys are u64")
    }
    fn write_u64(&mut self, k: u64) {
        // The map takes its places by the low bits, a product's weak ones.
        self.0 = k ^ k >> 32;
    }
}

/// No entry follows.
const END: u32 = u32::MAX;
/// Room made with the first view, so that the map does not grow (all of it
/// moved, under the write lock) while the title plays its first minutes.
const ROOM: usize = 28_000;

pub(in crate::descriptor) struct Index {
    /// None: not looked at yet (nothing is held).
    hashed: Option<bool>,
    tree: BTreeMap<View, u32>,
    /// The first entry of each hash, and the entry after each.
    heads: HashMap<u64, u32, BuildHasherDefault<AsIs>>,
    next: Vec<u32>,
    len: usize,
}

fn hash_of(view: &View) -> u64 {
    entries::hash(&entries::words_of(view))
}

impl Index {
    pub(super) const fn new() -> Index {
        Index {
            hashed: None,
            tree: BTreeMap::new(),
            heads: HashMap::with_hasher(BuildHasherDefault::new()),
            next: Vec::new(),
            len: 0,
        }
    }

    /// The entry of `list` that holds `view`.
    pub(in crate::descriptor) fn get(&self, list: &[(View, u32)], view: &View) -> Option<u32> {
        if self.hashed != Some(true) {
            return self.tree.get(view).copied();
        }
        let mut i = *self.heads.get(&hash_of(view))?;
        while i != END {
            if list[i as usize].0 == *view {
                return Some(i);
            }
            i = self.next[i as usize];
        }
        None
    }

    /// Entry `i` holds `view`, which no entry held.
    pub(super) fn insert(&mut self, view: &View, i: u32) {
        let hashed = *self.hashed.get_or_insert_with(|| {
            std::env::var_os("VICTORY_VIEW_INDEX_HASH").is_none_or(|v| v != "0")
        });
        self.len += 1;
        if !hashed {
            self.tree.insert(view.clone(), i);
            return;
        }
        if self.next.is_empty() {
            self.heads.reserve(ROOM);
            self.next.reserve(ROOM);
        }
        if self.next.len() <= i as usize {
            self.next.resize(i as usize + 1, END);
        }
        self.next[i as usize] = self.heads.insert(hash_of(view), i).unwrap_or(END);
    }

    /// Entry `i`, which holds `view`, is to hold it no more.
    pub(in crate::descriptor) fn remove(&mut self, view: &View, i: u32) {
        if self.hashed != Some(true) {
            self.len -= usize::from(self.tree.remove(view).is_some());
            return;
        }
        let h = hash_of(view);
        let Some(head) = self.heads.get_mut(&h) else {
            return;
        };
        let after = self.next[i as usize];
        if *head == i {
            if after == END {
                self.heads.remove(&h);
            } else {
                *head = after;
            }
        } else {
            let mut at = *head;
            while self.next[at as usize] != i {
                at = self.next[at as usize];
                if at == END {
                    return;
                }
            }
            self.next[at as usize] = after;
        }
        self.next[i as usize] = END;
        self.len -= 1;
    }

    /// Every entry that holds a view.
    pub(in crate::descriptor) fn entries(&self) -> Vec<u32> {
        if self.hashed != Some(true) {
            return self.tree.values().copied().collect();
        }
        let mut out = Vec::with_capacity(self.len);
        for &head in self.heads.values() {
            let mut i = head;
            while i != END {
                out.push(i);
                i = self.next[i as usize];
            }
        }
        out
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Views put in and taken out in any order are found as in a tree, also
    /// where many of them have one hash.
    #[test]
    fn finds_what_a_tree_finds() {
        for one_hash in [false, true] {
            let mut x = Index::new();
            x.hashed = Some(true);
            let mut list: Vec<(View, u32)> = (0..300u64)
                .map(|i| (View::Constant(i << 8, 256), 1))
                .collect();
            let mut held: BTreeMap<u32, ()> = BTreeMap::new();
            let mut seed = 0x9E37_79B9u64;
            for step in 0..6000 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let i = (seed % 300) as u32;
                if one_hash {
                    // All of them on one chain, as a hash of the same view.
                    step_on_one_chain(&mut x, &mut held, i);
                } else if held.remove(&i).is_some() {
                    x.remove(&list[i as usize].0.clone(), i);
                } else {
                    x.insert(&list[i as usize].0, i);
                    held.insert(i, ());
                }
                assert_eq!(x.len(), held.len());
                if step % 50 == 0 {
                    let mut all = x.entries();
                    all.sort_unstable();
                    assert_eq!(all, held.keys().copied().collect::<Vec<_>>());
                    if !one_hash {
                        for (i, (view, _)) in list.iter().enumerate() {
                            let want = held.contains_key(&(i as u32)).then_some(i as u32);
                            assert_eq!(x.get(&list, view), want);
                        }
                    }
                }
            }
            list.clear();
        }
    }

    fn step_on_one_chain(x: &mut Index, held: &mut BTreeMap<u32, ()>, i: u32) {
        let same = View::Constant(0, 0);
        if held.remove(&i).is_some() {
            x.remove(&same, i);
        } else {
            x.insert(&same, i);
            held.insert(i, ());
        }
    }
}
