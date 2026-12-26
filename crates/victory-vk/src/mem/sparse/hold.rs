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
//! - alone, in a small flush behind the one that a batch waits for, and then
//!   **no batch waits for it** (below); or
//! - never, when the title maps another page there first: that page's bind
//!   replaces it.
//!
//! **Held binds go apart** (`VICTORY_VK_SPARSE_HOLD_SPLIT`, on; `=0`: they
//! ride any flush that has to be made, once their readers are done). A flush
//! takes WDDM about 2.3 ms and 0.01 ms for each run, with no wait on the card
//! at all, and in runs 2885 and 2886 88 % of the held pages rode on flushes
//! that a batch waited for. So a needed flush holds only what the release
//! needs, and [`SparsePool::queue_held`] drains the rest behind it. The binds
//! share one queue, which runs them in order: a drain still holds up the next
//! needed bind while it runs. Hence few and short ones: at most one a frame,
//! and none while another is on its way unless [`hold_cap`] is reached.
//!
//! **A drain waits until it is worth a flush** (`VICTORY_VK_SPARSE_HOLD_BATCH_MB`,
//! 32; `=0`: once a page is [`HOLD_FRAMES`] old, [`DRAIN_RUNS`] runs). Run 2888
//! sent 1,622 drains in 170 s, 5.8 ms each on the queue, and one needed bind in
//! ten was behind one. All that a drain is for is the memory of freed pages, so
//! that is what it is measured by: it goes once the held pages keep that much
//! from the free list, once they keep some and the list is nearly dry, or after
//! [`IDLE_FRAMES`]. It takes the runs that free the most first ([`FULL_RUNS`]).
//! A page that waits longer is also likelier to be mapped again, and then costs
//! no zero bind at all.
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
//!
//! **Nor do the weak names and pins before the unmap**
//! (`VICTORY_VK_SPARSE_REMAP_EXACT_WAIT`, on; `=0` off). A page unmapped and
//! mapped again within a few frames still had the newest batch in its frozen
//! stamp, from a view that names GiBs or from a descriptor that some list might
//! use: 1,319 binds of run 2888 waited 9.6 ms each. By the rule above nothing
//! reads the page through those any more, so a page that the *title* took away
//! or replaced ([`Readers::gone`]) waits only for work that names it strongly
//! ([`SparsePool::exact`]: lists' own ranges and the releases' copies). A page
//! that only we took (the reclaim, the texture bypass, packing) is still the
//! title's to read: its remap waits for every reader, as before.
//!
//! A strong name of more than `VICTORY_VK_SPARSE_STRONG_MAX_MB` counts as a weak
//! one here ([`strong`](super::strong)): it is a view without a size of its own.
//! Nor does it make a zero bind of such a page go out ahead of its release.
//!
//! What the old backing holds is safe either way: it is freed at the epoch of
//! the release that unbinds it, or a later one, which covers every value handed
//! to both queues by then, weak readers included. No one can write to it before.

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_mem::fxhash::{FxHashMap, FxHashSet};
use victory_mem::{Backing, Bind, PAGE, Range};

use super::{POOL_BASE, POOL_SIZE, PageMap, SparsePool};

mod frozen;
pub(super) use frozen::Frozen;

/// Frames after which held binds whose readers are done go out alone.
const HOLD_FRAMES: u32 = 8;
/// Frames more that they wait for a release that sends no bind of its own (the
/// queue is then likelier to be idle).
const QUIET_FRAMES: u32 = 4;
/// Most runs in a drain: about 1.3 ms on top of what any flush takes.
const DRAIN_RUNS: usize = 128;
/// The same past [`hold_cap`]: 2.6 ms, one a frame. There is no point at which
/// all go at once: runs 2885 and 2886 held some 75 pages a frame.
const FULL_RUNS: usize = 256;
/// With a batch size: held pages that free nothing, or too little, go after
/// this many frames, and such drains are [`IDLE_GAP`] frames apart.
const IDLE_FRAMES: u32 = 240;
const IDLE_GAP: u32 = 30;
/// Freed pages held (8 MiB) that are worth a drain when the free list is
/// nearly dry.
const DRY_MIN: usize = 128;
/// The grain of [`Hold::near`].
const NEAR: u64 = 4 << 20;
/// A drain of fewer pages waits until they are old.
const DRAIN_MIN: usize = 64;

pub(super) fn on_unless_off(name: &str) -> bool {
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

/// `VICTORY_VK_SPARSE_HOLD_SPLIT` (module notes).
fn hold_split_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_unless_off("VICTORY_VK_SPARSE_HOLD_SPLIT"))
}

/// `VICTORY_VK_SPARSE_REMAP_EXACT_WAIT` (module notes). Needs the unmap stamps.
pub fn remap_exact_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_unless_off("VICTORY_VK_SPARSE_REMAP_EXACT_WAIT") && unmap_stamp_on())
}

/// `VICTORY_VK_SPARSE_HOLD_BATCH_MB` in pages (module notes).
fn hold_batch() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        parse_batch(
            std::env::var("VICTORY_VK_SPARSE_HOLD_BATCH_MB")
                .ok()
                .as_deref(),
        )
    })
}

fn parse_batch(v: Option<&str>) -> usize {
    let mb = match v.map(str::trim) {
        Some("off") => 0,
        v => v.and_then(|v| v.parse::<usize>().ok()).unwrap_or(32),
    };
    mb.min(1024) * ((1 << 20) / PAGE as usize)
}

/// The pages held before the ones whose readers are done go out alone at
/// once: 64 MiB, 16 MiB on a card near its budget. Without the split all go
/// at twice this, with their waits.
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

/// The ranges that a release's lists name (title addresses).
#[derive(Clone, Copy, Debug, Default)]
pub struct Names<'a> {
    /// Strongly.
    pub all: &'a [Range],
    /// Of them, without the broad ones ([`strong`](super::strong)).
    pub exact: &'a [Range],
    pub weak: &'a [Range],
}

/// Strong names, none of them broad.
impl<'a, T: AsRef<[Range]> + ?Sized> From<&'a T> for Names<'a> {
    fn from(r: &'a T) -> Self {
        Names {
            all: r.as_ref(),
            exact: r.as_ref(),
            weak: &[],
        }
    }
}

/// Who may still read what the card shows at a page: `[graphics, compute]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Readers {
    /// By any name, a weak one and a pin included.
    pub all: [u64; 2],
    /// By a strong name, or a copy of ours.
    pub exact: [u64; 2],
    /// By a broad name (counters only).
    pub broad: [u64; 2],
    /// The title unmapped the page or mapped another there.
    pub gone: bool,
}

struct Held {
    /// What the card shows there.
    was: Backing,
    since: u32,
}

/// Held binds sent alone, until they land.
struct Flight {
    value: u64,
    /// Sorted pool offsets: pages that the title still has, and those it took
    /// away.
    pages: Vec<u64>,
    gone: Vec<u64>,
    shown: FxHashSet<Backing>,
}

#[derive(Default)]
pub(super) struct Hold {
    on: bool,
    /// Held binds never share a needed flush (`hold_split_on`).
    split: bool,
    /// `remap_exact_on`.
    pub(super) exact_wait: bool,
    /// `hold_batch`, and the frame of the last drain.
    batch: usize,
    drained: u32,
    /// The first frame in which a drain was due, until it goes.
    due: Option<u32>,
    /// Backings that this release took from pages the title still has.
    taken: FxHashSet<Backing>,
    /// The release's frame, and the last one that looked for a drain.
    pub(super) frame: u32,
    looked: Option<u32>,
    /// No held bind is older than this (it may be newer).
    oldest: u32,
    /// Where the next drain starts, so that every address gets its turn.
    cursor: u64,
    /// The pages held by this release, for [`SparsePool::hold_sources`], and
    /// where the backing under a held page went (`sparse::SRC_TITLE`..).
    fresh: Vec<(u64, Backing)>,
    srcs: PageMap<usize>,
    /// The readers of a page that the title can no longer reach, by pool
    /// offset. For pages with real backing on the card.
    pub(super) frozen: Frozen,
    /// The zero binds held, by pool offset.
    held: BTreeMap<u64, Held>,
    /// How many of them are in each [`NEAR`] bytes of the pool: a release asks
    /// for hundreds of names, and nearly all have none (empty: none ever).
    near: Vec<u16>,
    /// The held pages that show each backing.
    shown: FxHashMap<Backing, Vec<u64>>,
    flights: Vec<Flight>,
    /// Freed backings that some address still shows.
    owed: Vec<Backing>,
    /// Pages a copy-back read or wrote: its transfer value (`u64::MAX` until
    /// the submitter says what it handed out).
    pub(super) copied: PageMap<u64>,
    pub(super) lanes: Lanes,
    /// Every graphics and compute value handed out, as of the last batch.
    pub(super) handed: [u64; 2],
    /// The queued batch holds only held binds: no batch waits for it.
    alone: bool,
    /// The binds put off.
    pub(super) later: super::later::Later,
    /// The stamps of broad names (made with the first one), and what the last
    /// batches named exactly: counters only.
    pub(super) broad: super::Stamps,
    pub(super) log: super::strong::Log,
}

/// `[held, taken back by a later bind, rode a flush, sent alone (pages),
/// flushes sent alone, not held: named or pinned, remapped pages with a
/// frozen stamp, of them with a newer live stamp, remaps that waited for a
/// copy-back, most pages held, most backings owed, held pages that a needed
/// flush took because its release names them, most runs in a drain]`.
static STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

fn stat(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// The 10 s line's `sparse_hold=`.
pub fn take_hold_report() -> String {
    let s: [u64; 13] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    format!(
        "hold={} split={} batch={} unmap_stamp={} held={} taken_back={} rode={} alone={}/{} not_held={} \
         frozen={} frozen_saved={} item_waits={} held_peak={} owed_peak={} named={} runs_max={} {}",
        sparse_hold_on(),
        hold_split_on(),
        hold_batch(),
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
        s[11],
        s[12],
        super::later::take_report(),
    )
}

/// `ranges` as sorted, disjoint pool offsets of whole pages.
pub(super) fn pool_pages(ranges: &[Range]) -> Vec<(u64, u64)> {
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

/// Calls `f` with the pool offsets of the pages that each of `ranges` touches
/// (`first..end`), as they come: one like the last is left out.
fn each_span(ranges: &[Range], mut f: impl FnMut(u64, u64)) {
    let mut last = (0, 0);
    for r in ranges {
        let end = r.end.min(POOL_BASE + POOL_SIZE);
        if r.start >= end {
            continue;
        }
        let span = (
            (r.start - POOL_BASE) / PAGE * PAGE,
            (end - POOL_BASE).next_multiple_of(PAGE),
        );
        if span != last {
            f(span.0, span.1);
            last = span;
        }
    }
}

pub(super) fn holds(v: &[(u64, u64)], off: u64) -> bool {
    let i = v.partition_point(|r| r.0 <= off);
    i > 0 && off < v[i - 1].1
}

impl Hold {
    pub(super) fn new(on: bool) -> Hold {
        Hold {
            on,
            split: hold_split_on(),
            exact_wait: remap_exact_on(),
            batch: hold_batch(),
            later: super::later::Later::new(on),
            ..Hold::default()
        }
    }

    fn put(&mut self, off: u64, was: Backing, since: u32) {
        if self.held.is_empty() {
            self.oldest = since;
        }
        if self.near.is_empty() {
            self.near = vec![0; (super::BUFFER_SIZE / NEAR) as usize + 1];
        }
        self.near[(off / NEAR) as usize] += 1;
        self.held.insert(off, Held { was, since });
        self.shown.entry(was).or_default().push(off);
    }

    /// Holds the zero bind of `off`, where the card shows `was`, from now on.
    pub(super) fn keep(&mut self, off: u64, was: Backing) {
        self.put(off, was, self.frame);
        self.fresh.push((off, was));
    }

    pub(super) fn is_held(&self, off: u64) -> bool {
        self.held.contains_key(&off)
    }

    /// A held page that shows `b` on the card.
    pub(super) fn shows(&self, b: Backing) -> Option<u64> {
        self.shown.get(&b).and_then(|v| v.first().copied())
    }

    /// The held bind of `off` goes; what the card shows there.
    pub(super) fn take(&mut self, off: u64) -> Option<Backing> {
        let was = self.held.remove(&off)?.was;
        self.near[(off / NEAR) as usize] -= 1;
        if let Some(v) = self.shown.get_mut(&was) {
            v.retain(|&o| o != off);
            if v.is_empty() {
                self.shown.remove(&was);
            }
        }
        Some(was)
    }

    fn ready(&self, off: u64) -> bool {
        let s = self.frozen.get(&off).map_or([u64::MAX; 2], |r| r.all);
        s[0] <= self.lanes.done[0]
            && s[1] <= self.lanes.done[1]
            // (A bind that waits for a copy-back holds up those behind it.)
            && !(self.split && self.copied.contains_key(&off))
            && !self.later.anchored(off)
    }

    /// The held pages of the next drain (module notes), in the order of their
    /// addresses from the cursor on, and their runs. `busy`: this release has
    /// sent a bind of its own. `span`: the zero page's size, past which a run
    /// ends.
    ///
    /// `free`: the pages in the pool's free list.
    fn drain(&mut self, busy: bool, span: u64, free: usize) -> (Vec<u64>, usize) {
        if self.batch > 0 {
            return self.batch_drain(busy, span, free);
        }
        let n = self.held.len();
        let frame = self.frame;
        let looked = |f: u32| frame.wrapping_sub(f) as i32 <= 0;
        if !self.split || n == 0 || self.looked.is_some_and(looked) {
            return (Vec::new(), 0);
        }
        let cap = hold_cap(crate::mem::vram_pressure());
        let old = |since: u32| frame.wrapping_sub(since) as i32 >= HOLD_FRAMES as i32;
        let wait = HOLD_FRAMES + if busy { QUIET_FRAMES } else { 0 };
        let aged = frame.wrapping_sub(self.oldest) as i32 >= wait as i32;
        let full = n >= cap;
        if !(aged || n >= cap / 2) || (!full && !self.flights.is_empty()) {
            return (Vec::new(), 0);
        }
        self.looked = Some(frame);
        let most = if full { FULL_RUNS } else { DRAIN_RUNS };
        let (mut go, mut runs, mut any_old) = (Vec::new(), 0, false);
        let mut next = None;
        let from = self.cursor;
        for (&off, h) in self.held.range(from..).chain(self.held.range(..from)) {
            if !self.ready(off) {
                continue;
            }
            if next != Some(off) || off % span == 0 {
                if runs == most {
                    break;
                }
                runs += 1;
            }
            next = Some(off + PAGE);
            any_old |= old(h.since);
            go.push(off);
        }
        if go.len() < DRAIN_MIN && !any_old {
            // Too few to be worth a flush yet.
            go.clear();
        }
        self.oldest = self.oldest_but(&go);
        if let Some(&last) = go.last() {
            self.cursor = last + PAGE;
        }
        (go, runs)
    }

    /// Since when the oldest held page but those of `go` is held: what the next
    /// look asks.
    fn oldest_but(&self, go: &[u64]) -> u32 {
        let go: super::PageSet = go.iter().copied().collect();
        let left = self.held.iter().filter(|(off, _)| !go.contains(off));
        left.map(|(_, h)| h.since)
            .min_by_key(|&s| s.wrapping_sub(self.frame) as i32)
            .unwrap_or(self.frame)
    }

    /// How many freed pages (`owed`) make a drain worth its flush.
    fn worth(&self) -> usize {
        self.batch
            .min(hold_cap(crate::mem::vram_pressure()) / 2)
            .max(1)
    }

    /// [`drain`](Self::drain) with `VICTORY_VK_SPARSE_HOLD_BATCH_MB`.
    fn batch_drain(&mut self, busy: bool, span: u64, free: usize) -> (Vec<u64>, usize) {
        let (n, frame) = (self.held.len(), self.frame);
        let since = |f: u32| frame.wrapping_sub(f) as i32;
        if !self.split || n == 0 || self.looked.is_some_and(|f| since(f) <= 0) {
            return (Vec::new(), 0);
        }
        let cap = hold_cap(crate::mem::vram_pressure());
        let owed = self.owed.len();
        // (`owed` also counts what is on its way: those drains end first.)
        let full = owed >= cap || n >= 4 * cap;
        let dry = owed >= DRY_MIN && free < super::free_cushion_pages() / 4;
        let idle =
            since(self.oldest) >= IDLE_FRAMES as i32 && since(self.drained) >= IDLE_GAP as i32;
        if !(full || dry || idle || owed >= self.worth()) {
            self.due = None;
            return (Vec::new(), 0);
        }
        if !full {
            if !self.flights.is_empty() {
                return (Vec::new(), 0);
            }
            let due = *self.due.get_or_insert(frame);
            if busy && !dry && since(due) < QUIET_FRAMES as i32 {
                return (Vec::new(), 0);
            }
        }
        self.looked = Some(frame);
        // The runs of the held pages whose readers are done: the first page,
        // the pages, and how many free their backing.
        let backs: FxHashSet<Backing> = self.owed.iter().copied().collect();
        let mut runs: Vec<(u64, u64, usize)> = Vec::new();
        for (&off, h) in &self.held {
            if !self.ready(off) {
                continue;
            }
            let frees = usize::from(backs.contains(&h.was));
            match runs.last_mut() {
                Some(r) if r.0 + r.1 * PAGE == off && off % span != 0 => {
                    r.1 += 1;
                    r.2 += frees;
                }
                _ => runs.push((off, 1, frees)),
            }
        }
        if !idle && n < 4 * cap {
            // The rest costs a bind and frees nothing: it may be mapped again.
            runs.retain(|r| r.2 > 0);
        }
        runs.sort_by_key(|r| std::cmp::Reverse((r.2, r.1)));
        runs.truncate(FULL_RUNS);
        let frees: usize = runs.iter().map(|r| r.2).sum();
        if frees < DRAIN_MIN && !idle && n < 4 * cap {
            // Too few to be worth a flush yet: the others are read still.
            return (Vec::new(), 0);
        }
        let go: Vec<u64> = (runs.iter())
            .flat_map(|r| (0..r.1).map(move |i| r.0 + i * PAGE))
            .collect();
        (self.drained, self.due) = (frame, None);
        self.oldest = self.oldest_but(&go);
        (go, runs.len())
    }
}

impl SparsePool {
    /// Turns the hold on or off (tests: the pool is shared), with drains as
    /// soon as pages are old ([`set_hold_batch`](Self::set_hold_batch)).
    /// Nothing may be held or in flight.
    #[cfg(test)]
    pub(crate) fn set_hold(&mut self, on: bool) {
        assert!(
            self.hold.held.is_empty() || !self.put_off().is_empty(),
            "binds are held"
        );
        self.hold = Hold::new(on);
        self.hold.batch = 0;
    }

    /// As `VICTORY_VK_SPARSE_HOLD_SPLIT` (tests of either way).
    #[cfg(test)]
    pub(crate) fn set_hold_split(&mut self, on: bool) {
        self.hold.split = on;
    }

    /// As `VICTORY_VK_SPARSE_HOLD_BATCH_MB`, in pages (tests).
    #[cfg(test)]
    pub(crate) fn set_hold_batch(&mut self, pages: usize) {
        self.hold.batch = pages;
    }

    /// As `VICTORY_VK_SPARSE_REMAP_EXACT_WAIT` (tests of either way).
    #[cfg(test)]
    pub(crate) fn set_exact_wait(&mut self, on: bool) {
        self.hold.exact_wait = on;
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
        h.later.landed(l.binds_done);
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

    /// The backings that this release took from pages the title still has where
    /// they were (the reclaim, the bypass, packing), before its
    /// [`bind_release`](Self::bind_release): a page that loses one of these was
    /// not replaced by the title, though it mapped there as well.
    pub fn note_taken(&mut self, backings: impl Iterator<Item = Backing>) {
        self.hold.taken.clear();
        self.hold.taken.extend(backings);
    }

    /// The live stamps of the page at `off`.
    fn live_readers(&self, off: u64) -> Readers {
        let page = (off / PAGE) as usize;
        Readers {
            all: self.stamps.get(page),
            exact: self.exact.get(page),
            broad: self.hold.broad.get(page),
            gone: false,
        }
    }

    /// [`readers_of`](Self::readers_of), not counted.
    pub(super) fn readers_at(&self, off: u64) -> Readers {
        let frozen = self.hold.frozen.get(&off).copied();
        frozen.unwrap_or_else(|| self.live_readers(off))
    }

    /// Whether the title took away or replaced the page at `off`.
    fn is_gone(&self, off: u64) -> bool {
        self.hold.frozen.get(&off).is_some_and(|r| r.gone)
    }

    /// Queues a release's `binds` ([`bind`](Self::bind)), and decides which
    /// zero binds wait for later and which held ones go with this release.
    /// Before any copy target is chosen: what is held now stays so until the
    /// next release, and `target` never names a held address.
    ///
    /// `changes`: the title's slot changes, closed with these binds. `names`:
    /// the ranges that this release's lists name. `pinned` is asked
    /// by title address, for pages that `binds` zeroes; answer from a look at
    /// the pins made before the unpin log was taken and stamped.
    ///
    /// Binds that nothing in the release reaches are put off, and earlier ones
    /// taken up again ([`later`](super::later)), if
    /// [`note_reach`](Self::note_reach) was called for it.
    pub fn bind_release<'a>(
        &mut self,
        binds: &[Bind],
        changes: &[Change],
        names: impl Into<Names<'a>>,
        pinned: &dyn Fn(u64) -> bool,
        frame: u32,
    ) {
        let names = names.into();
        self.replace_later(binds);
        self.bind_held(binds, changes, &names, pinned, frame);
        self.put_off_or_apply(&names);
    }

    fn bind_held(
        &mut self,
        binds: &[Bind],
        changes: &[Change],
        named: &Names,
        pinned: &dyn Fn(u64) -> bool,
        frame: u32,
    ) {
        let off_of = |va: u64| va.checked_sub(POOL_BASE).filter(|&o| o < POOL_SIZE);
        for c in changes.iter().filter(|c| !c.mapped) {
            let Some(off) = off_of(c.va) else { continue };
            if let Some(r) = self.hold.frozen.get_mut(&off) {
                // (Held since the reclaim took its bytes, say.)
                r.gone = true;
            } else if self.bound.at.contains_key(&off) {
                let mut r = self.live_readers(off);
                if c.pinned {
                    r.all = self.hold.handed;
                }
                r.gone = true;
                self.hold.frozen.insert(off, r);
            }
        }
        // (Which zero binds are queued at all is decided below.)
        self.bind_all(binds, self.hold.on);
        for c in changes.iter().filter(|c| c.mapped) {
            let Some(off) = off_of(c.va) else { continue };
            let was = self.queue.before.get(&off).copied().flatten();
            if self.changes_page(off) {
                // Another page mapped over it, with no unmap between.
                if let Some(was) = was
                    && !self.hold.taken.contains(&was)
                {
                    let mut r = self.live_readers(off);
                    if c.pinned {
                        r.all = self.hold.handed;
                    }
                    self.hold.frozen.or_insert(off, r).gone = true;
                }
            } else if !self.hold.held.contains_key(&off) {
                // The backing that the card has there: reachable again.
                self.hold.frozen.remove(&off);
            }
        }
        self.hold.frame = frame;
        self.hold.fresh.clear();
        if !self.hold.on {
            return;
        }
        // Hold the zero binds that nothing here can reach.
        let zero: Vec<(u64, Backing)> = self
            .queue
            .before
            .iter()
            .filter(|(off, _)| !self.bound.at.contains_key(off))
            .filter_map(|(&off, &was)| Some((off, was?)))
            .collect();
        let split = self.hold.split;
        // (A release names hundreds of ranges: sorted only when asked for.)
        let (names, exact) = if zero.is_empty() && (split || self.hold.held.is_empty()) {
            (Vec::new(), Vec::new())
        } else {
            (pool_pages(named.all), pool_pages(named.exact))
        };
        for (off, was) in zero {
            let pin =
                off < POOL_SIZE && !self.hold.frozen.contains_key(&off) && pinned(POOL_BASE + off);
            // (A broad name says nothing of a page that the title took away.)
            let by = if self.is_gone(off) { &exact } else { &names };
            if pin || holds(by, off) {
                self.queue.set(off, self.zero, off % self.zero_span);
                stat(5, 1);
                continue;
            }
            self.queue.before.remove(&off);
            let r = self.live_readers(off);
            self.hold.frozen.or_insert(off, r);
            self.hold.put(off, was, frame);
            self.hold.fresh.push((off, was));
            stat(0, 1);
        }
        // Send the held ones that are due.
        let h = &self.hold;
        if h.held.is_empty() {
            return;
        }
        STATS[9].fetch_max(h.held.len() as u64, Relaxed);
        if split {
            // Only what this release's lists name goes with its binds; the
            // rest behind them (`queue_held`).
            let mut must = Vec::new();
            for (ranges, gone) in [(named.all, false), (named.exact, true)] {
                each_span(ranges, |a, b| {
                    let near = (a / NEAR) as usize..=((b - 1) / NEAR) as usize;
                    if h.near[near].iter().any(|&n| n > 0) {
                        must.extend(h.held.range(a..b).map(|(&off, _)| (off, gone)));
                    }
                });
            }
            for (off, gone) in must {
                // (Ranges may overlap.)
                if self.hold.held.contains_key(&off) && self.is_gone(off) == gone {
                    self.queue_zero(off);
                    stat(11, 1);
                }
            }
            return;
        }
        let must: Vec<u64> = h
            .held
            .keys()
            .copied()
            .filter(|&off| holds(&names, off))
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
            .filter(|&off| all || h.ready(off) || holds(&names, off))
            .collect();
        for &off in &go {
            self.queue_zero(off);
        }
        if !go.is_empty() {
            self.hold.alone = !rides;
            stat(if rides { 2 } else { 3 }, go.len() as u64);
        }
    }

    /// The held bind of `off` joins the queued batch.
    fn queue_zero(&mut self, off: u64) {
        let was = self.hold.take(off);
        self.queue.note_before(off, was);
        self.queue.set(off, self.zero, off % self.zero_span);
    }

    /// Whether this release's [`bind_release`](Self::bind_release) held a bind.
    pub fn held_any(&self) -> bool {
        !self.hold.fresh.is_empty()
    }

    /// Where the backings of the pages that this release's
    /// [`bind_release`](Self::bind_release) held went, for the flush that
    /// sends them (counters only).
    pub fn hold_sources(&mut self, src: &dyn Fn(Backing) -> usize) {
        let h = &mut self.hold;
        for (off, was) in std::mem::take(&mut h.fresh) {
            h.srcs.insert(off, src(was));
        }
    }

    pub(super) fn held_source(&self, off: u64) -> Option<usize> {
        self.hold.srcs.get(&off).copied()
    }

    /// Queues the held binds that are due (module notes) as a batch of their
    /// own, for which no batch waits; whether there are any. Call when the
    /// release's own batch is sent: `busy`, whether it had one.
    pub fn queue_held(&mut self, busy: bool) -> bool {
        if !self.queue.is_empty() || !self.queue.before.is_empty() {
            return false;
        }
        let (go, runs) = self.hold.drain(busy, self.zero_span, self.free_count);
        if go.is_empty() {
            return false;
        }
        for &off in &go {
            self.queue_zero(off);
        }
        self.hold.alone = true;
        stat(3, go.len() as u64);
        STATS[12].fetch_max(runs as u64, Relaxed);
        true
    }

    /// Whether the queued batch changes what the card shows at `off`.
    pub(super) fn changes_page(&self, off: u64) -> bool {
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
    ///
    /// Or because of a bind that rode with an earlier release, as
    /// [`bind_release`](Self::bind_release) found.
    pub fn flight_wait<'a>(&self, names: impl Into<Names<'a>>) -> u64 {
        let mut wait = self.hold.later.wait();
        if self.hold.flights.is_empty() {
            return wait;
        }
        let names = names.into();
        for (ranges, gone) in [(names.all, false), (names.exact, true)] {
            each_span(ranges, |a, b| {
                for f in &self.hold.flights {
                    let pages = if gone { &f.gone } else { &f.pages };
                    if f.value > wait {
                        let i = pages.partition_point(|&off| off < a);
                        if pages.get(i).is_some_and(|&off| off < b) {
                            wait = f.value;
                        }
                    }
                }
            });
        }
        wait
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
    pub(super) fn readers_of(&self, off: u64) -> Readers {
        let live = self.live_readers(off);
        match self.hold.frozen.get(&off) {
            Some(&f) => {
                stat(6, 1);
                stat(7, u64::from(f.all != live.all));
                f
            }
            None => live,
        }
    }

    /// The batch goes out with bind value `value`.
    pub(super) fn hold_sent(&mut self, value: u64) {
        let gone: Vec<bool> = self.remapped.iter().map(|r| self.is_gone(r.0)).collect();
        for (off, _) in &self.remapped {
            self.hold.frozen.remove(off);
            self.hold.srcs.remove(off);
        }
        if std::mem::take(&mut self.hold.alone) {
            stat(4, 1);
            let sorted = |want: bool| {
                let mut v: Vec<u64> = (self.remapped.iter().zip(&gone))
                    .filter(|&(_, &gone)| gone == want)
                    .map(|(r, _)| r.0)
                    .collect();
                v.sort_unstable();
                v
            };
            self.hold.flights.push(Flight {
                value,
                pages: sorted(false),
                gone: sorted(true),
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

    /// Bytes in freed backings that wait for their address's bind.
    pub fn owed_bytes(&self) -> u64 {
        self.hold.owed.len() as u64 * PAGE
    }

    /// Those that are free soon, so the budget's reclaim counts them as free:
    /// not the ones that a drain leaves until there are more.
    pub fn owed_soon_bytes(&self) -> u64 {
        let h = &self.hold;
        let rest = if h.batch > 0 && h.split { h.worth() } else { 0 };
        h.owed.len().saturating_sub(rest) as u64 * PAGE
    }
}

#[cfg(test)]
mod tests;
