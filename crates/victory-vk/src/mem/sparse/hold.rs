//! Which sparse binds a batch waits for, and what each bind waits for.
//!
//! Run 2880 (`drive-heavy`, 5070 Ti): 93 % of the pool's bind flushes were
//! remaps, one with nearly every release, and the batch behind each waited
//! for it: 4-13 ms in which the card had work and ran none. Two rules here
//! take most of those waits away.
//!
//! **Zero binds are held** (`VICTORY_VK_SPARSE_HOLD`, on; `=0` off). A bind
//! of the zero page over a real backing only takes away what the title can
//! no longer reach: its page went (a section freed, another page mapped
//! there that nothing has named yet) or its bytes left the pool (the
//! reclaim, the texture bypass). No list needs that bind before it runs. So
//! it is kept back, and goes out
//! - with a flush that has to be made anyway, once its readers are done (it
//!   then adds no wait); or
//! - alone, after [`HOLD_FRAMES`] frames or past [`hold_cap`] pages, and then
//!   **no batch waits for it**; or
//! - never, when the title maps another page there first: that page's bind
//!   replaces it.
//!
//! Until it lands the card shows the old bytes at the address, so a backing
//! that was freed meanwhile stays out of the free list
//! ([`SparsePool::settle_free`]) until no address shows it. A page that a
//! list of this release names, or that a live descriptor pins (and the title
//! did not unmap), is not held: its bind goes out ahead of the batch, as
//! before.
//!
//! **An unmap ends a page's readers** (`VICTORY_VK_SPARSE_UNMAP_STAMP`, on;
//! `=0` off). H30's stamps say which work may touch a page, but a weak name
//! (a root view, named to the end of its home: GiBs) stamps every page in it
//! with every batch, and a pinned page counts as read by everything. So the
//! remap of a page whose old mapping went away long ago waited for the newest
//! batch: a drain. The title must be done with a page when it unmaps it (as
//! under D3D12), so the stamp is frozen there: later weak names and pins of
//! the address say nothing about the old bytes. A strong name still counts.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_mem::{Backing, Bind, PAGE, Range};

use super::{POOL_BASE, POOL_SIZE, SparsePool};

/// Frames after which held binds whose readers are done go out alone.
const HOLD_FRAMES: u32 = 8;

fn on_unless_off(name: &str) -> bool {
    !matches!(
        std::env::var(name).as_deref().map(str::trim),
        Ok("0") | Ok("off")
    )
}

/// `VICTORY_VK_SPARSE_HOLD` (module notes). Needs H30's stamps and the prune.
pub fn sparse_hold_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on_unless_off("VICTORY_VK_SPARSE_HOLD")
            && super::sparse_narrow_wait_on()
            && super::sparse_prune_on()
    })
}

/// `VICTORY_VK_SPARSE_UNMAP_STAMP` (module notes). Needs what the hold needs.
pub fn unmap_stamp_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on_unless_off("VICTORY_VK_SPARSE_UNMAP_STAMP")
            && super::sparse_narrow_wait_on()
            && super::sparse_prune_on()
    })
}

/// The pages held before the ones whose readers are done go out alone at
/// once: 64 MiB, 16 MiB on a card near its budget. At twice this all go,
/// with their waits.
fn hold_cap(p: crate::mem::VramPressure) -> usize {
    if p >= crate::mem::VramPressure::High {
        256
    } else {
        1024
    }
}

/// What the card has reached, as the submitter saw it before a release.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lanes {
    /// Graphics and compute values completed.
    pub done: [u64; 2],
    /// The last transfer value handed to Vulkan, and the last completed.
    pub items: u64,
    pub items_done: u64,
    /// The last value completed on the timeline that the binds signal.
    pub binds_done: u64,
}

/// A slot change of the title's ([`victory_mem::PageTable::take_map_log`]).
#[derive(Clone, Copy, Debug)]
pub struct Change {
    pub va: u64,
    pub mapped: bool,
    /// Whether the page was pinned when the log was read (asked before the
    /// unpin log is taken, as `MemRelease::flush_binds` does).
    pub pinned: bool,
}

struct Held {
    /// What the card shows there.
    was: Backing,
    since: u32,
}

/// Held binds sent alone, until they land.
struct Flight {
    value: u64,
    pages: HashSet<u64>,
    shown: HashSet<Backing>,
}

#[derive(Default)]
pub(super) struct Hold {
    on: bool,
    /// The readers of a page that the title can no longer reach: `[graphics,
    /// compute]`, by pool offset. For pages with real backing on the card.
    pub(super) frozen: BTreeMap<u64, [u64; 2]>,
    /// The zero binds held, by pool offset.
    held: BTreeMap<u64, Held>,
    /// How many held pages show each backing.
    shown: HashMap<Backing, u32>,
    flights: Vec<Flight>,
    /// Freed backings that some address still shows.
    owed: Vec<Backing>,
    /// Pages a copy-back read or wrote: its transfer value (`u64::MAX` until
    /// the submitter says what it handed out).
    copied: HashMap<u64, u64>,
    pub(super) lanes: Lanes,
    /// Every graphics and compute value handed out, as of the last batch.
    pub(super) handed: [u64; 2],
    /// The queued batch holds only held binds: no batch waits for it.
    alone: bool,
}

/// `[held, taken back by a later bind, rode a flush, sent alone (pages),
/// flushes sent alone, not held: named or pinned, remapped pages with a
/// frozen stamp, of them with a newer live stamp, remaps that waited for a
/// copy-back, most pages held, most backings owed]`.
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

fn stat(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// The 10 s line's `sparse_hold=`.
pub fn take_hold_report() -> String {
    let s: [u64; 11] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    format!(
        "hold={} unmap_stamp={} held={} taken_back={} rode={} alone={}/{} not_held={} \
         frozen={} frozen_saved={} item_waits={} held_peak={} owed_peak={}",
        sparse_hold_on(),
        unmap_stamp_on(),
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
        s[8],
        s[9],
        s[10],
    )
}

/// `ranges` as sorted, disjoint pool offsets of whole pages.
fn pool_pages(ranges: &[Range]) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = ranges
        .iter()
        .filter_map(|r| {
            let end = r.end.min(POOL_BASE + POOL_SIZE);
            (r.start < end).then(|| {
                (
                    (r.start - POOL_BASE) / PAGE * PAGE,
                    (end - POOL_BASE).next_multiple_of(PAGE),
                )
            })
        })
        .collect();
    v.sort_unstable();
    v.dedup_by(|b, a| {
        let joins = b.0 <= a.1;
        if joins {
            a.1 = a.1.max(b.1);
        }
        joins
    });
    v
}

fn holds(v: &[(u64, u64)], off: u64) -> bool {
    let i = v.partition_point(|r| r.0 <= off);
    i > 0 && off < v[i - 1].1
}

impl Hold {
    pub(super) fn new(on: bool) -> Hold {
        Hold {
            on,
            ..Hold::default()
        }
    }

    fn put(&mut self, off: u64, was: Backing, since: u32) {
        self.held.insert(off, Held { was, since });
        *self.shown.entry(was).or_default() += 1;
    }

    /// The held bind of `off` goes; what the card shows there.
    pub(super) fn take(&mut self, off: u64) -> Option<Backing> {
        let was = self.held.remove(&off)?.was;
        if let Some(n) = self.shown.get_mut(&was) {
            *n -= 1;
            if *n == 0 {
                self.shown.remove(&was);
            }
        }
        Some(was)
    }

    fn ready(&self, off: u64) -> bool {
        let s = self.frozen.get(&off).copied().unwrap_or([u64::MAX; 2]);
        s[0] <= self.lanes.done[0] && s[1] <= self.lanes.done[1]
    }
}

impl SparsePool {
    /// Turns the hold on or off (tests: the pool is shared). Nothing may be
    /// held or in flight.
    #[cfg(test)]
    pub(crate) fn set_hold(&mut self, on: bool) {
        assert!(self.hold.held.is_empty(), "binds are held");
        self.hold = Hold::new(on);
    }

    /// Forgets what is held (tests, at their end: the pool is shared, and
    /// each test has addresses and timelines of its own).
    #[cfg(test)]
    pub(crate) fn clear_hold(&mut self) {
        self.hold = Hold::new(false);
    }

    /// What the card has reached, before a release's binds are taken in.
    pub fn note_lanes(&mut self, l: Lanes) {
        let h = &mut self.hold;
        h.lanes = l;
        h.flights.retain(|f| f.value > l.binds_done);
        for v in h.copied.values_mut() {
            *v = (*v).min(l.items);
        }
        h.copied.retain(|_, v| *v > l.items_done);
    }

    /// Every graphics and compute value handed out by now: the readers of a
    /// page that a descriptor pins.
    pub fn note_handed(&mut self, v: [u64; 2]) {
        self.hold.handed = v;
    }

    pub fn handed(&self) -> [u64; 2] {
        self.hold.handed
    }

    /// A copy-back (being recorded, on the transfer timeline) copies the page
    /// at pool offset `off`: a remap of it waits for that item.
    pub fn note_copied(&mut self, off: u64) {
        self.hold.copied.insert(off / PAGE * PAGE, u64::MAX);
    }

    /// Queues a release's `binds` ([`bind`](Self::bind)), and decides which
    /// zero binds wait for later and which held ones go with this release.
    /// Before any copy target is chosen: what is held now stays so until the
    /// next release, and `target` never names a held address.
    ///
    /// `changes`: the title's slot changes, closed with these binds. `named`:
    /// the ranges that this release's lists name strongly. `pinned` is asked
    /// by title address, for pages that `binds` zeroes; answer from a look at
    /// the pins made before the unpin log was taken and stamped.
    pub fn bind_release(
        &mut self,
        binds: &[Bind],
        changes: &[Change],
        named: &[Range],
        pinned: &dyn Fn(u64) -> bool,
        frame: u32,
    ) {
        let off_of = |va: u64| va.checked_sub(POOL_BASE).filter(|&o| o < POOL_SIZE);
        for c in changes.iter().filter(|c| !c.mapped) {
            if let Some(off) = off_of(c.va)
                && self.bound.at.contains_key(&off)
                && !self.hold.frozen.contains_key(&off)
            {
                let s = if c.pinned {
                    self.hold.handed
                } else {
                    self.stamps.get((off / PAGE) as usize)
                };
                self.hold.frozen.insert(off, s);
            }
        }
        self.bind(binds);
        // Mapped again with the backing the card has there: reachable again.
        for c in changes.iter().filter(|c| c.mapped) {
            if let Some(off) = off_of(c.va)
                && !self.hold.held.contains_key(&off)
                && !self.changes_page(off)
            {
                self.hold.frozen.remove(&off);
            }
        }
        if !self.hold.on {
            return;
        }
        let named = pool_pages(named);
        // Hold the zero binds that nothing here can reach.
        let zero: Vec<(u64, Backing)> = self
            .queue
            .before
            .iter()
            .filter(|(off, _)| !self.bound.at.contains_key(off))
            .filter_map(|(&off, &was)| Some((off, was?)))
            .collect();
        for (off, was) in zero {
            let pin =
                off < POOL_SIZE && !self.hold.frozen.contains_key(&off) && pinned(POOL_BASE + off);
            if pin || holds(&named, off) {
                stat(5, 1);
                continue;
            }
            self.queue.before.remove(&off);
            self.queue.cut(off);
            let s = self.stamps.get((off / PAGE) as usize);
            self.hold.frozen.entry(off).or_insert(s);
            self.hold.put(off, was, frame);
            stat(0, 1);
        }
        // Send the held ones that are due.
        let h = &self.hold;
        if h.held.is_empty() {
            return;
        }
        STATS[9].fetch_max(h.held.len() as u64, Relaxed);
        let must: Vec<u64> = h
            .held
            .keys()
            .copied()
            .filter(|&off| holds(&named, off))
            .collect();
        let rides = !must.is_empty()
            || self
                .queue
                .before
                .keys()
                .copied()
                .any(|off| self.changes_page(off));
        let cap = hold_cap(crate::mem::vram_pressure());
        let old = h
            .held
            .values()
            .any(|x| frame.wrapping_sub(x.since) >= HOLD_FRAMES);
        let all = h.held.len() >= 2 * cap;
        if !(rides || old || all || h.held.len() >= cap) {
            return;
        }
        let go: Vec<u64> = h
            .held
            .keys()
            .copied()
            .filter(|&off| all || h.ready(off) || holds(&named, off))
            .collect();
        for &off in &go {
            let was = self.hold.take(off);
            self.queue.note_before(off, was);
            self.queue.set(off, self.zero, off % self.zero_span);
        }
        if !go.is_empty() {
            self.hold.alone = !rides;
            stat(if rides { 2 } else { 3 }, go.len() as u64);
        }
    }

    /// Whether the queued batch changes what the card shows at `off`.
    fn changes_page(&self, off: u64) -> bool {
        self.queue
            .before
            .get(&off)
            .is_some_and(|was| self.bound.at.get(&off) != was.as_ref())
    }

    /// Whether the batch in the queue holds only held binds, so that no work
    /// has to wait for it.
    pub fn alone(&self) -> bool {
        self.hold.alone
    }

    /// The bind value that a release naming `named` must wait for because of
    /// held binds sent alone and not landed (0: none).
    pub fn flight_wait(&self, named: &[Range]) -> u64 {
        if self.hold.flights.is_empty() {
            return 0;
        }
        let named = pool_pages(named);
        self.hold
            .flights
            .iter()
            .filter(|f| f.pages.iter().any(|&off| holds(&named, off)))
            .map(|f| f.value)
            .max()
            .unwrap_or(0)
    }

    /// The transfer value that the batch's remapped pages wait for: their
    /// last copy-back's (0: none). `every`: the last one handed out (a remap
    /// that waits for every reader).
    pub(super) fn item_wait(&self, every: bool) -> u64 {
        if !self.remap {
            return 0;
        }
        let l = self.hold.lanes;
        let v = if every {
            l.items
        } else {
            self.remapped
                .iter()
                .filter_map(|(off, _)| self.hold.copied.get(off).copied())
                .max()
                .unwrap_or(0)
                .min(l.items)
        };
        if v > l.items_done {
            stat(8, 1);
            v
        } else {
            0
        }
    }

    /// The readers of a remapped page: its frozen stamp, else its live one.
    pub(super) fn readers_of(&self, off: u64) -> [u64; 2] {
        let live = self.stamps.get((off / PAGE) as usize);
        match self.hold.frozen.get(&off) {
            Some(&f) => {
                stat(6, 1);
                stat(7, u64::from(f != live));
                f
            }
            None => live,
        }
    }

    /// The batch goes out with bind value `value`.
    pub(super) fn hold_sent(&mut self, value: u64) {
        for (off, _) in &self.remapped {
            self.hold.frozen.remove(off);
        }
        if std::mem::take(&mut self.hold.alone) {
            stat(4, 1);
            self.hold.flights.push(Flight {
                value,
                pages: self.remapped.iter().map(|r| r.0).collect(),
                shown: self.remapped.iter().map(|r| r.1).collect(),
            });
        }
    }

    /// The backings that may go back to the free list at the end of this
    /// release's epoch, out of `free` (freed by it) and those freed earlier:
    /// the ones that no held or unlanded bind leaves on the card. Call once
    /// the release's binds are sent. The rest wait here.
    pub fn settle_free(&mut self, free: Vec<Backing>) -> Vec<Backing> {
        let h = &mut self.hold;
        if h.owed.is_empty() && h.shown.is_empty() && h.flights.is_empty() {
            return free;
        }
        h.owed.extend(free);
        let (shown, flights) = (&h.shown, &h.flights);
        let (keep, ready) = std::mem::take(&mut h.owed)
            .into_iter()
            .partition(|b| shown.contains_key(b) || flights.iter().any(|f| f.shown.contains(b)));
        h.owed = keep;
        STATS[10].fetch_max(h.owed.len() as u64, Relaxed);
        ready
    }

    /// Bytes in freed backings that wait for their address's bind: free soon,
    /// so the budget's reclaim counts them as free.
    pub fn owed_bytes(&self) -> u64 {
        self.hold.owed.len() as u64 * PAGE
    }
}

#[cfg(test)]
mod tests;
