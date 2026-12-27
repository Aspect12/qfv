//! The title's buffers in pieces that each change copies one of
//! (`VICTORY_EXTENT_COW`, on; `=0`: [`super::extent_snap::Snap`], the whole
//! table copied again after changes).
//!
//! The flat copy was rebuilt by whichever recording thread first found it
//! stale, over every buffer and under one mutex, and the other recording
//! threads waited for it: 3 ms of a 40 ms frame in the dense city (5600X, 12-26),
//! where streaming makes and frees buffers all the time. Here [`super::register`]
//! and [`super::unregister`] publish the next table themselves: one piece of at
//! most [`MOST`] buffers and the list of pieces are copied. A recording thread
//! takes the current one and never waits for a rebuild.
//!
//! The answers are those of `Snap::find`: the highest [`LOOK`] buffers at or
//! below the address, the first going down that holds it.

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, RwLock, TryLockError};

use super::extent_snap::{Found, LOOK};

/// The most buffers of a piece; a fuller one is halved.
const MOST: usize = 128;
/// A piece with fewer is joined to its neighbour if both fit in half of it.
const FEW: usize = 24;

#[derive(Clone, Copy)]
struct Buffer {
    key: (u64, usize),
    end: u64,
}

/// The table at one count of [`super::BUFFERS_GEN`], in key order.
#[derive(Clone, Default)]
pub(super) struct Table {
    pub(super) count: u64,
    /// No piece is empty.
    pieces: Vec<Arc<Vec<Buffer>>>,
    /// Each piece's first start.
    firsts: Vec<u64>,
}

impl Table {
    /// The piece that `key` is in or goes into.
    fn piece_of(&self, key: (u64, usize)) -> usize {
        self.pieces
            .partition_point(|p| p[0].key <= key)
            .saturating_sub(1)
    }

    fn put(&mut self, at: usize, piece: Vec<Buffer>) {
        self.firsts[at] = piece[0].key.0;
        self.pieces[at] = Arc::new(piece);
    }

    fn take_out(&mut self, at: usize) -> Arc<Vec<Buffer>> {
        self.firsts.remove(at);
        self.pieces.remove(at)
    }

    /// With a buffer more (or its end changed), as of `count`.
    fn with(&self, count: u64, key: (u64, usize), end: u64) -> Table {
        let mut t = self.clone();
        t.count = count;
        let new = Buffer { key, end };
        if t.pieces.is_empty() {
            t.firsts.push(key.0);
            t.pieces.push(Arc::new(vec![new]));
            return t;
        }
        let at = t.piece_of(key);
        let old = &t.pieces[at];
        let mut piece = Vec::with_capacity(old.len() + 1);
        piece.extend_from_slice(old);
        match piece.binary_search_by_key(&key, |b| b.key) {
            Ok(i) => piece[i] = new,
            Err(i) => piece.insert(i, new),
        }
        if piece.len() > MOST {
            let upper = piece.split_off(piece.len() / 2);
            t.firsts.insert(at + 1, upper[0].key.0);
            t.pieces.insert(at + 1, Arc::new(upper));
        }
        t.put(at, piece);
        t
    }

    /// Without the buffer of `key`, as of `count`.
    fn without(&self, count: u64, key: (u64, usize)) -> Table {
        let mut t = self.clone();
        t.count = count;
        if t.pieces.is_empty() {
            return t;
        }
        let at = t.piece_of(key);
        let Ok(i) = t.pieces[at].binary_search_by_key(&key, |b| b.key) else {
            return t;
        };
        let mut piece = t.pieces[at].to_vec();
        piece.remove(i);
        if piece.is_empty() {
            t.take_out(at);
            return t;
        }
        if piece.len() < FEW
            && let Some(next) = t.pieces.get(at + 1)
            && piece.len() + next.len() <= MOST / 2
        {
            piece.extend_from_slice(next);
            t.take_out(at + 1);
        }
        t.put(at, piece);
        t
    }

    /// The buffer that holds `address`, and the addresses around it with the
    /// same answer.
    pub(super) fn find(&self, address: u64) -> Found {
        let above = self.firsts.partition_point(|&s| s <= address);
        let Some(mut at) = above.checked_sub(1) else {
            return Found {
                lo: 0,
                hi: self.firsts.first().copied().unwrap_or(u64::MAX),
                extent: None,
            };
        };
        let mut piece = &self.pieces[at][..];
        let mut i = piece.partition_point(|b| b.key.0 <= address);
        // Every address below the next start sees the same buffers.
        let hi = match piece.get(i) {
            Some(b) => b.key.0,
            None => self.firsts.get(above).copied().unwrap_or(u64::MAX),
        };
        let mut lo = piece[i - 1].key.0;
        for _ in 0..LOOK {
            if i == 0 {
                if at == 0 {
                    break;
                }
                at -= 1;
                piece = &self.pieces[at];
                i = piece.len();
            }
            i -= 1;
            let b = piece[i];
            if b.end > address {
                return Found {
                    lo,
                    hi: hi.min(b.end),
                    extent: Some((b.key.0, b.end - b.key.0)),
                };
            }
            // An address below its end would have found this one.
            lo = lo.max(b.end);
        }
        Found {
            lo,
            hi,
            extent: None,
        }
    }
}

/// The current table: the last few published, and which is the newest. A
/// reader holds a place's lock for the copy of one `Arc`, and a writer takes
/// only a place that is not the newest: a reader meets a writer only if the
/// table moved on by all the places meanwhile, and then looks again.
struct Current {
    places: [RwLock<Option<Arc<Table>>>; 8],
    newest: AtomicUsize,
}

static CURRENT: Current = Current {
    places: [const { RwLock::new(None) }; 8],
    newest: AtomicUsize::new(0),
};

impl Current {
    fn get(&self) -> Option<Arc<Table>> {
        loop {
            match self.places[self.newest.load(SeqCst)].try_read() {
                Ok(t) => return t.clone(),
                Err(TryLockError::Poisoned(t)) => return t.into_inner().clone(),
                Err(TryLockError::WouldBlock) => std::hint::spin_loop(),
            }
        }
    }

    /// One writer at a time (the callers hold the table's lock).
    fn set(&self, table: Table) {
        let mut table = Some(Arc::new(table));
        let newest = self.newest.load(SeqCst);
        for step in 1.. {
            let at = (newest + step) % self.places.len();
            if at == newest {
                // Every other place has a reader in it.
                std::thread::yield_now();
                continue;
            }
            let mut place = match self.places[at].try_write() {
                Ok(p) => p,
                Err(TryLockError::Poisoned(p)) => p.into_inner(),
                Err(TryLockError::WouldBlock) => continue,
            };
            let old = std::mem::replace(&mut *place, table.take());
            drop(place);
            self.newest.store(at, SeqCst);
            drop(old);
            return;
        }
    }
}

/// `VICTORY_EXTENT_COW` (on; `=0` off). (Fixed at the first ask: the table has
/// every buffer or none.)
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_EXTENT_COW").map_or(true, |v| v.trim() != "0"))
}

/// The newest table.
pub(super) fn current() -> Option<Arc<Table>> {
    CURRENT.get()
}

/// A buffer entered the table, which is at `count` now. Under its write lock.
pub(super) fn added(count: u64, key: (u64, usize), end: u64) {
    let t = CURRENT.get().unwrap_or_default();
    CURRENT.set(t.with(count, key, end));
}

/// A buffer left the table, which is at `count` now. Under its write lock.
pub(super) fn removed(count: u64, key: (u64, usize)) {
    let t = CURRENT.get().unwrap_or_default();
    CURRENT.set(t.without(count, key));
}

#[cfg(test)]
mod tests;
