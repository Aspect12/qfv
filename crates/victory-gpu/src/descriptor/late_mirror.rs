//! Records of the mip hooks whose host descriptors are made off the title's
//! thread (`VICTORY_VK_MIPS_LATE_MIRROR`, on; `=0`: at the call, as before).
//!
//! The title swaps in every job whose reads have landed, all in one call on
//! the thread that puts its command lists together, with no limit of its own: a
//! camera over a streaming boundary brings hundreds of view writes at once. The
//! title needs the record at the slot when its call returns (it reads the slot
//! back, copies it, compares it). The host descriptor is for the card, and no
//! card work of the title's sees the heap before the next [`sync_heaps`], which
//! mirrors the slots the title writes itself in the same way.
//!
//! So the call stores the record and leaves the slot here. The threads of the
//! background sync take the slots at once; [`finish`] does what is left, over the
//! sync's threads, before any list of the submit goes to the card.
//!
//! Invariants:
//! - What is queued is a slot, not a view: its bytes are read when it is
//!   mirrored, so a slot written again meanwhile gets what it holds then.
//! - The bytes are read again after the descriptor is stored, and mirrored again
//!   if they changed: whoever wrote them mirrored them either after us (its
//!   descriptor stands) or before us (ours is put right here).
//! - A copy out of a queued slot carries the slot's last-seen record, which is
//!   not its bytes: `vkdesc::own_copied` or the sync sees that and mirrors the
//!   destination from its own bytes, as for a slot the title wrote itself.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*, fence};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use super::*;

/// Slots a thread takes at a time.
const CHUNK: usize = 8;
/// The background is woken at this many slots queued, and again at each
/// multiple of [`WAKE_AGAIN`] (it looks by itself every 1 to 2 ms).
const WAKE: usize = 8;
const WAKE_AGAIN: usize = 128;
/// [`finish`] asks the sync's threads to help from this many slots on.
const SPLIT: usize = 4 * CHUNK;

struct Queue {
    /// Slots as the hooks left them, in order.
    new: Vec<u64>,
    /// Slots being handed out: sorted, each once; from the end.
    work: Vec<u64>,
    /// Threads that mirror a chunk.
    active: usize,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    new: Vec::new(),
    work: Vec::new(),
    active: 0,
});
static DONE: Condvar = Condvar::new();
/// Slots pushed that are not mirrored yet.
static PENDING: AtomicUsize = AtomicUsize::new(0);

/// `[slots left, slots mirrored by the background, by a submit, submits that
/// found some, their ns, the longest's]` since the last [`line`].
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn queue() -> MutexGuard<'static, Queue> {
    QUEUE.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn on() -> bool {
    crate::toggled!("VICTORY_VK_MIPS_LATE_MIRROR", on)
}

/// The slot at `handle` holds a new record, whose host descriptor is to be made
/// before the next submit.
pub(super) fn push(handle: u64) {
    PENDING.fetch_add(1, SeqCst);
    let n = {
        let mut q = queue();
        q.new.push(handle);
        q.new.len()
    };
    COUNTS[0].fetch_add(1, Relaxed);
    if n == WAKE || n.is_multiple_of(WAKE_AGAIN) {
        BG_SYNC.wake_bg.notify_all();
    }
}

/// The chunk a thread has out; its slots count as mirrored when it is dropped.
struct Out(usize);

impl Out {
    fn take(slots: &mut Vec<u64>) -> Option<Out> {
        let mut q = queue();
        if q.work.is_empty() {
            let q = &mut *q;
            std::mem::swap(&mut q.new, &mut q.work);
            let all = q.work.len();
            // Slots of a page stay on one shard of the reverse map; a slot
            // written twice is mirrored once.
            q.work.sort_unstable();
            q.work.dedup();
            PENDING.fetch_sub(all - q.work.len(), SeqCst);
        }
        let at = q.work.len().saturating_sub(CHUNK);
        slots.clear();
        slots.extend(q.work.drain(at..));
        if slots.is_empty() {
            return None;
        }
        q.active += 1;
        Some(Out(slots.len()))
    }
}

impl Drop for Out {
    fn drop(&mut self) {
        let mut q = queue();
        q.active -= 1;
        PENDING.fetch_sub(self.0, SeqCst);
        if q.active == 0 {
            DONE.notify_all();
        }
    }
}

/// Mirrors the queued slots, chunk by chunk, until none is left. Returns how
/// many. The caller holds no lock of the descriptors'.
fn drain() -> u64 {
    if PENDING.load(SeqCst) == 0 {
        return 0;
    }
    let _up = lock_ceiling();
    let mut slots = Vec::with_capacity(CHUNK);
    let mut done = 0;
    while let Some(out) = Out::take(&mut slots) {
        // Held through the chunk: a heap, and its title memory, stay.
        let heaps = SHADER_HEAPS.read().unwrap_or_else(PoisonError::into_inner);
        for &handle in &slots {
            mirror_now(&heaps, handle);
        }
        drop(heaps);
        drop(out);
        done += slots.len() as u64;
    }
    done
}

/// The host descriptor of what the slot at `handle` holds now (nothing for a
/// slot whose heap has gone).
fn mirror_now(heaps: &[(u64, u64, usize)], handle: u64) {
    let Some(&(.., at)) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))
    else {
        return;
    };
    // SAFETY: registered heaps are live while the list is read-locked.
    let heap = unsafe { &*(at as *const Heap) };
    let Some(index) = heap.index(handle) else {
        return;
    };
    // (Bounded: a slot written over and over is its writer's to mirror.)
    for _ in 0..8 {
        let words = record_words(handle);
        crate::vkdesc::mirror_words(heap, index, words);
        fence(SeqCst);
        if record_words(handle) == words {
            break;
        }
    }
}

/// The background sync's part: what is queued now.
pub(super) fn help() {
    let n = drain();
    if n > 0 {
        COUNTS[1].fetch_add(n, Relaxed);
    }
}

/// Every slot queued before this call is mirrored when it returns.
pub(super) fn finish() {
    let pending = PENDING.load(SeqCst);
    if pending == 0 {
        return;
    }
    let started = std::time::Instant::now();
    let n = AtomicU64::new(0);
    let job = || {
        n.fetch_add(drain(), Relaxed);
    };
    let threads = sync_threads();
    if pending >= SPLIT && threads > 1 && crate::sync_join::on() {
        crate::sync_join::run(threads.min(pending.div_ceil(CHUNK)), job);
    } else {
        job();
    }
    // The chunks the background has out.
    let mut q = queue();
    while q.active > 0 {
        q = DONE.wait(q).unwrap_or_else(PoisonError::into_inner);
    }
    drop(q);
    let ns = started.elapsed().as_nanos() as u64;
    COUNTS[2].fetch_add(n.into_inner(), Relaxed);
    COUNTS[3].fetch_add(1, Relaxed);
    COUNTS[4].fetch_add(ns, Relaxed);
    COUNTS[5].fetch_max(ns, Relaxed);
}

/// Slots left for later since the last line, who mirrored them, and what the
/// submits spent on it: in ms, all and the longest.
pub(crate) fn line() -> String {
    let [left, background, submit, submits, ns, max] =
        std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    format!(
        "late_mirror={left}/bg:{background}/submit:{submit}/submits:{submits}/{:.1}/{:.2}",
        ns as f64 / 1e6,
        max as f64 / 1e6
    )
}

/// Tests: the background sync does not run in them.
#[cfg(test)]
pub(crate) fn help_for_test() {
    help();
}

/// Tests: the slots not mirrored yet.
#[cfg(test)]
pub(crate) fn pending() -> usize {
    PENDING.load(SeqCst)
}
