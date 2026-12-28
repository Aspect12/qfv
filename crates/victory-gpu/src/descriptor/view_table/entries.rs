//! The entries of the view table, found without its lock
//! (`VICTORY_VIEW_FIND`, on; `=0`: by the thread's memo, then under the lock,
//! which is also the way of a view that is not found here).
//!
//! A view at a texture handle is an entry, and the title makes one for every
//! texture a draw reads. The thread's memo holds 256 of them; a miss took the
//! table's read lock, whose count all recording threads write, for a tree walk of
//! some sixteen compares.
//!
//! Every thread reads the same two tables: which entry a view may be
//! ([`FIND`]), and what each entry holds ([`HELD`]). Invariant: an entry's words
//! are written only while its [`live`] generation is 0, under the table's write
//! lock; so words read between two looks at one generation other than 0 are
//! that generation's view.

use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering::*, fence};

use super::*;

pub(super) fn on() -> bool {
    #[cfg(test)]
    if tests::OFF.load(Relaxed) {
        return false;
    }
    crate::toggled!("VICTORY_VIEW_FIND", on)
}

/// A view as words: its kind, then its fields. Two views have the same words
/// only if they are the same.
pub(in crate::descriptor) type Words = [u32; 32];

const PLACED_KIND: u32 = 6;

/// The [`Words`] of a view of placed memory.
#[inline]
pub(in crate::descriptor) fn placed_words_of(
    unordered: bool,
    resource: &[u32; 14],
    desc: &[u32; 16],
) -> Words {
    let mut w = [0; 32];
    w[0] = PLACED_KIND | u32::from(unordered) << 8;
    w[1..15].copy_from_slice(resource);
    w[15..31].copy_from_slice(desc);
    w
}

pub(super) fn words_of(view: &View) -> Words {
    let mut w = [0; 32];
    let pair = |v: u64| [v as u32, (v >> 32) as u32];
    match view {
        View::Constant(address, size) => {
            w[0] = 1;
            w[1..3].copy_from_slice(&pair(*address));
            w[3] = *size;
        }
        View::Shader(resource, desc) => {
            w[0] = 2 | u32::from(desc.is_some()) << 8;
            w[1..3].copy_from_slice(&pair(*resource as u64));
            w[5..15].copy_from_slice(&desc.unwrap_or_default());
        }
        View::Unordered(resource, counter, desc) => {
            w[0] = 3 | u32::from(desc.is_some()) << 8;
            w[1..3].copy_from_slice(&pair(*resource as u64));
            w[3..5].copy_from_slice(&pair(*counter as u64));
            w[5..15].copy_from_slice(&desc.unwrap_or_default());
        }
        View::Sampler(d) => {
            w[0] = 4;
            w[1..14].copy_from_slice(d);
        }
        View::ConsoleSampler(d) => {
            w[0] = 5;
            w[1..28].copy_from_slice(d);
        }
        View::Placed(unordered, resource, desc) => {
            return placed_words_of(*unordered, resource, desc);
        }
    }
    w
}

/// Its 16 lanes folded in pairs, as [`crate::front_cache::shape_hash`].
#[inline]
pub(super) fn hash(w: &Words) -> u64 {
    let lane = |i: usize| u64::from(w[2 * i]) | u64::from(w[2 * i + 1]) << 32;
    let mut h = 0x8ebc_6af0_9c88_c6e3u64;
    for i in 0..8 {
        let k = (i as u64).wrapping_mul(0x5899_65cc_7537_4cc3);
        let p = u128::from(lane(2 * i) ^ 0xa076_1d64_78bd_642f ^ k)
            * u128::from(lane(2 * i + 1) ^ 0xe703_7ed1_a0b4_28db);
        h = h.rotate_left(23) ^ p as u64 ^ (p >> 64) as u64;
    }
    h.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Eight places, in one line, for the views of a hash: `hash's top half << 32 |
/// entry + 1` (0: free).
#[repr(align(64))]
struct Bucket([AtomicU64; 8]);

const BUCKETS: usize = 1 << 15;
static FIND: [Bucket; BUCKETS] = [const { Bucket([const { AtomicU64::new(0) }; 8]) }; BUCKETS];

/// The words of each entry, by chunks that are made as the entries grow.
#[repr(align(64))]
struct Held([AtomicU32; 32]);

const CHUNK: usize = 1024;
const CHUNKS: usize = 128;
static HELD: [AtomicPtr<[Held; CHUNK]>; CHUNKS] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; CHUNKS];

fn held(i: u32) -> Option<&'static Held> {
    let chunk = HELD.get(i as usize / CHUNK)?.load(Acquire);
    // SAFETY: a chunk, once made, is never freed.
    (!chunk.is_null()).then(|| unsafe { &(*chunk)[i as usize % CHUNK] })
}

fn place(i: u32, h: u64) -> (&'static Bucket, u64) {
    let bucket = &FIND[h as u32 as usize % BUCKETS];
    (bucket, h >> 32 << 32 | (u64::from(i) + 1))
}

/// The entry and generation that hold the view of words `w`.
#[inline]
pub(in crate::descriptor) fn find(w: &Words) -> Option<[u32; 2]> {
    let h = hash(w);
    let (bucket, tag) = place(0, h);
    for p in &bucket.0 {
        let e = p.load(Acquire);
        if e >> 32 != tag >> 32 || e as u32 == 0 {
            continue;
        }
        let i = e as u32 - 1;
        let (Some(generation), Some(held)) = (live(i), held(i)) else {
            continue;
        };
        let differs = held
            .0
            .iter()
            .zip(w)
            .fold(0, |d, (a, b)| d | (a.load(Relaxed) ^ b));
        fence(Acquire);
        if generation != 0 && differs == 0 && live(i) == Some(generation) {
            return Some([i, generation]);
        }
    }
    None
}

/// What [`words_of`] made `w` of.
fn view_of(w: &Words) -> Option<View> {
    fn part<const N: usize>(w: &Words, at: usize) -> [u32; N] {
        std::array::from_fn(|i| w[at + i])
    }
    let pair = |at: usize| u64::from(w[at]) | u64::from(w[at + 1]) << 32;
    let flag = w[0] >> 8 != 0;
    let desc = || flag.then(|| part(w, 5));
    Some(match w[0] & 0xff {
        1 => View::Constant(pair(1), w[3]),
        2 => View::Shader(pair(1) as usize, desc()),
        3 => View::Unordered(pair(1) as usize, pair(3) as usize, desc()),
        4 => View::Sampler(part(w, 1)),
        5 => View::ConsoleSampler(part(w, 1)),
        PLACED_KIND => View::Placed(flag, part(w, 1), part(w, 15)),
        _ => return None,
    })
}

/// The view of entry `i`, if it holds it under `generation` (not 0) and its
/// words are here.
pub(super) fn view(i: u32, generation: u32) -> Option<View> {
    let held = held(i)?;
    if generation == 0 || live(i)? != generation {
        return None;
    }
    let w: Words = std::array::from_fn(|k| held.0[k].load(Relaxed));
    fence(Acquire);
    (live(i)? == generation).then(|| view_of(&w)).flatten()
}

/// Entry `i` is to hold `view` instead of `old`, which it held before (`None`:
/// nothing). Under the table's write lock, while `i` has no [`live`]
/// generation.
pub(super) fn put(i: u32, old: Option<&View>, view: &View) {
    if let Some(old) = old {
        let (bucket, e) = place(i, hash(&words_of(old)));
        for p in &bucket.0 {
            if p.load(Relaxed) == e {
                p.store(0, Relaxed);
            }
        }
    }
    let Some(chunk) = HELD.get(i as usize / CHUNK) else {
        return;
    };
    if chunk.load(Acquire).is_null() {
        let new: Box<[Held]> = (0..CHUNK)
            .map(|_| Held([const { AtomicU32::new(0) }; 32]))
            .collect();
        let Ok(new) = <Box<[Held; CHUNK]>>::try_from(new) else {
            return;
        };
        chunk.store(Box::into_raw(new), Release);
    }
    let Some(held) = held(i) else { return };
    // The generation's 0 is seen by whoever sees one of the words.
    fence(Release);
    let w = words_of(view);
    for (to, &from) in held.0.iter().zip(&w) {
        to.store(from, Relaxed);
    }
    let (bucket, e) = place(i, hash(&w));
    // A place that is free, or whose entry is: a view with neither is found
    // under the lock.
    let gone = |p: &&AtomicU64| {
        let e = p.load(Relaxed) as u32;
        e == 0 || live(e - 1).unwrap_or(0) == 0
    };
    if let Some(p) = bucket.0.iter().find(gone) {
        p.store(e, Release);
    }
}

#[cfg(test)]
pub(in crate::descriptor) mod tests;
