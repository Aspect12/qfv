//! vk-l3-desc-shrink: the lookup of textures by their engine id
//! (`Textures::ids`), direct-indexed by [`TextureId`] instead of hashed.
//!
//! uProf 1710: `Textures::by_id` ran at IPC 0.36 (a hash, a control-byte
//! probe and a bucket read per call, all random). Texture ids are dense:
//! they start at 1, grow by one per texture (twins share the counter) and
//! are never reused. Ids map to fixed chunks of [`CHUNK`] entries; a chunk
//! is allocated on its first insert and freed when its last entry goes, so
//! memory follows the live textures, not the watermark (old ids die with
//! their textures; only the small chunk-pointer list grows with the
//! watermark: 8 bytes per [`CHUNK`] ids).
//!
//! The map has its own locks, so that a lookup does not wait for the texture
//! table's: chunks are spread over [`SHARDS`] read-write locks, each held for
//! one entry only. They are leaves: nothing is dropped or called under them but
//! a `Weak`. A writer holds `Table`'s lock too, which keeps the two in step.

use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard, Weak};

use victory_mem::TextureId;

/// Entries per chunk (1 KiB of `Option<Weak<_>>`).
const CHUNK: usize = 128;
/// Locks: chunk `c` is under `c % SHARDS`.
const SHARDS: usize = 16;

struct Chunk<T> {
    live: usize,
    slots: [Option<Weak<T>>; CHUNK],
}

type Chunks<T> = Vec<Option<Box<Chunk<T>>>>;

/// A lock on its own cache line.
#[repr(align(64))]
struct Shard<T>(RwLock<Chunks<T>>);

impl<T> Shard<T> {
    #[inline]
    fn read(&self) -> RwLockReadGuard<'_, Chunks<T>> {
        self.0.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, Chunks<T>> {
        self.0.write().unwrap_or_else(|e| e.into_inner())
    }
}

pub(super) struct IdMap<T> {
    shards: [Shard<T>; SHARDS],
}

impl<T> Default for IdMap<T> {
    fn default() -> Self {
        IdMap {
            shards: std::array::from_fn(|_| Shard(RwLock::new(Vec::new()))),
        }
    }
}

/// `id`'s shard, its chunk there and its place in the chunk.
#[inline]
fn split(id: TextureId) -> (usize, usize, usize) {
    let i = id.0 as usize;
    let c = i / CHUNK;
    (c % SHARDS, c / SHARDS, i % CHUNK)
}

impl<T> IdMap<T> {
    #[inline]
    pub(super) fn get(&self, id: &TextureId) -> Option<Weak<T>> {
        let (s, c, i) = split(*id);
        self.shards[s].read().get(c)?.as_ref()?.slots[i].clone()
    }

    #[inline]
    pub(super) fn contains_key(&self, id: &TextureId) -> bool {
        let (s, c, i) = split(*id);
        let chunks = self.shards[s].read();
        matches!(chunks.get(c), Some(Some(chunk)) if chunk.slots[i].is_some())
    }

    /// Returns the entry `id` had.
    pub(super) fn insert(&self, id: TextureId, w: Weak<T>) -> Option<Weak<T>> {
        let (s, c, i) = split(id);
        let mut chunks = self.shards[s].write();
        if c >= chunks.len() {
            chunks.resize_with(c + 1, || None);
        }
        let chunk = chunks[c].get_or_insert_with(|| {
            Box::new(Chunk {
                live: 0,
                slots: std::array::from_fn(|_| None),
            })
        });
        let old = chunk.slots[i].replace(w);
        if old.is_none() {
            chunk.live += 1;
        }
        old
    }

    pub(super) fn remove(&self, id: &TextureId) -> Option<Weak<T>> {
        let (s, c, i) = split(*id);
        let mut chunks = self.shards[s].write();
        let cell = chunks.get_mut(c)?;
        let chunk = cell.as_mut()?;
        let old = chunk.slots[i].take()?;
        chunk.live -= 1;
        if chunk.live == 0 {
            *cell = None;
        }
        Some(old)
    }

    /// Every entry, by ascending id. A shard at a time: an entry put in or
    /// taken out meanwhile is there or not, as it falls.
    pub(super) fn entries(&self) -> Vec<(TextureId, Weak<T>)> {
        let mut out = Vec::new();
        for (s, shard) in self.shards.iter().enumerate() {
            for (c, chunk) in shard.read().iter().enumerate() {
                let Some(chunk) = chunk else { continue };
                let first = (c * SHARDS + s) * CHUNK;
                out.extend(chunk.slots.iter().enumerate().filter_map(|(i, w)| {
                    w.as_ref()
                        .map(|w| (TextureId((first + i) as u32), w.clone()))
                }));
            }
        }
        out.sort_unstable_by_key(|(id, _)| id.0);
        out
    }

    #[cfg(test)]
    pub(super) fn clear(&self) {
        for s in &self.shards {
            s.write().clear();
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries().len()
    }

    /// Chunks allocated now (tests).
    #[cfg(test)]
    fn chunks_live(&self) -> usize {
        let live = |s: &Shard<T>| s.read().iter().flatten().count();
        self.shards.iter().map(live).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn id_map_inserts_gets_removes_and_frees_chunks() {
        let m: IdMap<u32> = IdMap::default();
        let held: Vec<Arc<u32>> = (0..1000u32).map(Arc::new).collect();
        for (n, a) in held.iter().enumerate() {
            assert!(
                m.insert(TextureId(n as u32 + 1), Arc::downgrade(a))
                    .is_none()
            );
        }
        assert_eq!(m.len(), 1000);
        assert!(!m.contains_key(&TextureId(0)));
        assert!(!m.contains_key(&TextureId(1001)));
        assert!(!m.contains_key(&TextureId(u32::MAX)));
        for n in 1..=1000u32 {
            let w = m.get(&TextureId(n)).unwrap();
            assert_eq!(*w.upgrade().unwrap(), n - 1);
        }
        // Replacing returns the old entry and keeps the count.
        let other = Arc::new(7u32);
        assert!(m.insert(TextureId(5), Arc::downgrade(&other)).is_some());
        assert_eq!(m.len(), 1000);
        assert_eq!(*m.get(&TextureId(5)).unwrap().upgrade().unwrap(), 7);
        // Removing every id of the first chunks frees them.
        let before = m.chunks_live();
        for n in 1..=600u32 {
            assert!(m.remove(&TextureId(n)).is_some());
            assert!(m.remove(&TextureId(n)).is_none());
            assert!(!m.contains_key(&TextureId(n)));
        }
        assert_eq!(m.len(), 400);
        assert!(m.chunks_live() < before);
        assert_eq!(m.chunks_live(), 1000 / CHUNK - 600 / CHUNK + 1);
        for n in 601..=1000u32 {
            assert!(m.contains_key(&TextureId(n)));
        }
        let ids: Vec<u32> = m.entries().iter().map(|(id, _)| id.0).collect();
        assert_eq!(ids, (601..=1000u32).collect::<Vec<_>>());
        m.clear();
        assert_eq!(m.len(), 0);
        assert!(m.get(&TextureId(700)).is_none());
        assert!(m.remove(&TextureId(700)).is_none());
    }

    /// A dead texture's entry is still found (as before): the callers check
    /// `strong_count` / `upgrade`.
    #[test]
    fn id_map_keeps_dead_weaks_until_removed() {
        let m: IdMap<u32> = IdMap::default();
        let a = Arc::new(1u32);
        m.insert(TextureId(3), Arc::downgrade(&a));
        drop(a);
        assert!(m.get(&TextureId(3)).is_some_and(|w| w.strong_count() == 0));
        assert!(m.remove(&TextureId(3)).is_some());
        assert_eq!(m.chunks_live(), 0);
    }

    /// Lookups beside a writer find every entry that stays, and never another
    /// id's.
    #[test]
    fn id_map_is_read_while_it_is_written() {
        let m: IdMap<u32> = IdMap::default();
        let held: Vec<Arc<u32>> = (0..4096u32).map(Arc::new).collect();
        let put = |n: u32| m.insert(TextureId(n), Arc::downgrade(&held[n as usize]));
        (0..4096).step_by(2).for_each(|n| drop(put(n)));
        let stop = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|s| {
            for t in 0..3u32 {
                let (m, stop) = (&m, &stop);
                s.spawn(move || {
                    let mut n = t;
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        n = (n * 5 + 1) % 4096;
                        let found = m.get(&TextureId(n)).and_then(|w| w.upgrade());
                        assert!(found.is_some() || n % 2 == 1, "{n}");
                        assert!(found.is_none_or(|a| *a == n));
                    }
                });
            }
            for _ in 0..20 {
                (1..4096).step_by(2).for_each(|n| drop(put(n)));
                (1..4096)
                    .step_by(2)
                    .for_each(|n| drop(m.remove(&TextureId(n))));
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        assert_eq!(m.len(), 2048);
    }
}
