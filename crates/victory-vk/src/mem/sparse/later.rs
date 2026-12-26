//! Binds that a release does not need, and remaps that need not wait.
//!
//! **Binds are put off** (`VICTORY_VK_SPARSE_DEFER=1`, off). The engine
//! asks for a bind as soon as the title maps a backed page, whether or not
//! anything reads it yet. A flush takes WDDM about 2.3 ms however little is in
//! it, and one page whose old bytes are still read made the whole flush wait,
//! and with it a release that never touches the page. So a bind stays here
//! until a release *reaches* its address:
//! - by any name of its lists: strong, broad or weak;
//! - by a descriptor that pins it, now or since the last release.
//!
//! These are all the ways a list gets at the pool (H30's audit,
//! [`sparse_narrow_wait_on`](super::sparse_narrow_wait_on)). That release takes
//! the bind with its own and waits for it, like any new page's. So no work sees
//! what the address showed before.
//!
//! A bind put off is, to the rest of the pool, one that the title has not made
//! yet: the address counts as unmapped, with its zero bind held
//! ([`hold`](super::hold)). So the old backing stays out of the free list while
//! the card shows it there, and no copy goes there. What is left is where copies
//! to and from the *new* backing go: to another address bound to it, or else to
//! a held one that still shows it on the card, whose zero bind then stays held
//! (an anchor). With neither, the bind goes now.
//!
//! When a release sends a needed bind anyway, those put off whose old bytes
//! nothing reads any more ride along: a run costs about 0.01 ms. A batch on the
//! other queue does not wait for that release, so one that reaches a page that
//! rode waits for its bind by value until it has landed. What nothing reaches
//! goes after [`AGE`] frames, in a flush of its own.
//!
//! **A long flush is split** (`VICTORY_VK_SPARSE_SPLIT_WAIT=1`, off). The
//! pages whose old bytes are read still go in a second flush behind the rest,
//! which runs while the readers finish. The release waits for the second, since
//! it needs both; a flush of its own costs 2.3 ms if the readers are done by
//! then, so this is only for a first part of [`SPLIT_RUNS`] runs or more.
//!
//! Both are off since run 2896: a drive had 4 to 8 flushes fewer in 10 s, for
//! 0.1 ms more preparation a frame and longer remaps (3.18 ms, then 4.03).

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use victory_mem::fxhash::FxHashMap;
use victory_mem::{Backing, Bind, PAGE, Range};

use super::hold::{Names, holds, on_unless_off, pool_pages, sparse_hold_on};
use super::{BindQueue, POOL_BASE, POOL_SIZE, PageSet, SparsePool};

/// Frames after which a bind goes though nothing reached its address.
const AGE: u32 = 30;
/// The most binds put off (64 MiB of addresses). From half of it on, parking
/// pages ride too.
const CAP: usize = 1024;
/// Runs in the part of a flush that waits for nothing that are worth a flush of
/// their own ([module notes](self)).
const SPLIT_RUNS: usize = 32;

/// Whether `name` is set to something other than `0` or `off`.
fn on_if_set(name: &str) -> bool {
    std::env::var_os(name).is_some() && on_unless_off(name)
}

/// `VICTORY_VK_SPARSE_DEFER` (module notes). Needs the held zero binds.
pub fn defer_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_if_set("VICTORY_VK_SPARSE_DEFER") && sparse_hold_on())
}

/// `VICTORY_VK_SPARSE_SPLIT_WAIT` (module notes).
pub fn split_wait_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        on_if_set("VICTORY_VK_SPARSE_SPLIT_WAIT")
            && super::sparse_narrow_wait_on()
            && super::sparse_prune_on()
    })
}

#[derive(Default)]
pub(super) struct Later {
    /// `defer_on`, `split_wait_on`.
    on: bool,
    split: bool,
    /// The binds put off: pool offset, the backing, since which frame.
    binds: BTreeMap<u64, (Backing, u32)>,
    /// Where copies of a backing go that no address is bound to
    /// (module notes), and the same by address.
    anchors: FxHashMap<Backing, u64>,
    anchored: PageSet,
    /// The pages that descriptors reach in the release under way, and what was
    /// unpinned before it ([`SparsePool::note_reach`]).
    reach: Option<(PageSet, Vec<Range>)>,
    /// Pages bound by this release without need, then by value until landed.
    riding: Vec<u64>,
    rode: Vec<(u64, Vec<u64>)>,
    /// The bind value among them that the release under way must wait for.
    wait: u64,
    /// The second flush of a split one: its binds and its remapped pages.
    second: Option<(BindQueue, Vec<(u64, Backing)>)>,
}

impl Later {
    pub(super) fn new(hold: bool) -> Later {
        Later {
            on: hold && defer_on(),
            split: split_wait_on(),
            ..Later::default()
        }
    }

    pub(super) fn anchored(&self, off: u64) -> bool {
        !self.anchored.is_empty() && self.anchored.contains(&off)
    }

    pub(super) fn anchor(&self, b: Backing) -> Option<u64> {
        self.anchors.get(&b).copied()
    }

    pub(super) fn landed(&mut self, done: u64) {
        self.rode.retain(|r| r.0 > done);
    }

    /// The bind value to wait for because the release reaches a page that rode.
    pub(super) fn wait(&self) -> u64 {
        self.wait
    }
}

/// `[put off, went once reached, of them reached by weak names alone, rode,
/// went by age, went for want of an address, replaced before they went,
/// releases that sent nothing for it, most put off, flushes split, pages in the
/// first part, in the second]`.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

fn stat(i: usize, n: u64) {
    STATS[i].fetch_add(n, Relaxed);
}

/// The end of the 10 s line's `sparse_hold=`.
pub(super) fn take_report() -> String {
    let s: [u64; 12] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed));
    format!(
        "defer[on={} put_off={} reached={} weakly={} rode={} aged={} homeless={} replaced={} \
         flushes_saved={} peak={}] split_wait[on={} n={} first={} second={}]",
        u8::from(defer_on()),
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
        s[8],
        u8::from(split_wait_on()),
        s[9],
        s[10],
        s[11],
    )
}

impl SparsePool {
    /// As `VICTORY_VK_SPARSE_DEFER` (tests of either way). Nothing may be put
    /// off.
    #[cfg(test)]
    pub(crate) fn set_defer(&mut self, on: bool) {
        assert!(self.hold.later.binds.is_empty(), "binds are put off");
        self.hold.later.on = on;
    }

    /// As `VICTORY_VK_SPARSE_SPLIT_WAIT` (tests of either way).
    #[cfg(test)]
    pub(crate) fn set_split_wait(&mut self, on: bool) {
        self.hold.later.split = on;
    }

    /// The pool offsets whose binds are put off (tests).
    #[cfg(test)]
    pub(crate) fn put_off(&self) -> Vec<u64> {
        self.hold.later.binds.keys().copied().collect()
    }

    /// The title addresses that the next release asks the pins about, besides
    /// those of its own binds. `None`: no bind is put off here, so none.
    pub fn reach_asks(&self) -> Option<Vec<u64>> {
        let l = &self.hold.later;
        l.on.then(|| {
            (l.binds.keys())
                .chain(l.rode.iter().flat_map(|r| &r.1))
                .filter(|&&off| off < POOL_SIZE)
                .map(|&off| POOL_BASE + off)
                .collect()
        })
    }

    /// Before a release's [`bind_release`](Self::bind_release): `pinned`, the
    /// title addresses that a descriptor pins of its binds and of
    /// [`reach_asks`](Self::reach_asks), and `unpinned`, what was unpinned since
    /// the last release (read after the pins). Without it nothing is put off.
    pub fn note_reach(&mut self, pinned: impl Iterator<Item = u64>, unpinned: &[Range]) {
        if self.hold.later.on {
            let pins = pinned.filter_map(|va| va.checked_sub(POOL_BASE)).collect();
            self.hold.later.reach = Some((pins, unpinned.to_vec()));
        }
    }

    /// The engine bound these addresses anew: what was put off there is moot.
    pub(super) fn replace_later(&mut self, binds: &[Bind]) {
        let l = &mut self.hold.later;
        l.wait = 0;
        l.riding.clear();
        if l.binds.is_empty() {
            return;
        }
        for b in binds {
            let gone = l.binds.remove(&(b.va - POOL_BASE));
            stat(6, u64::from(gone.is_some()));
        }
    }

    /// Which of the binds queued by this release, and of those put off before,
    /// go with it (module notes). After all else is queued.
    pub(super) fn put_off_or_apply(&mut self, names: &Names) {
        let l = &self.hold.later;
        if !l.on && l.binds.is_empty() && l.anchors.is_empty() {
            return;
        }
        let Some((pins, unpinned)) = self.hold.later.reach.take() else {
            let all: Vec<u64> = self.hold.later.binds.keys().copied().collect();
            for off in all {
                self.apply(off);
            }
            self.anchor_all();
            return;
        };
        let queued: Vec<u64> = (self.queue.before.keys().copied())
            .filter(|&off| self.changes_page(off))
            .collect();
        let l = &self.hold.later;
        if queued.is_empty() && l.binds.is_empty() && l.rode.is_empty() {
            return;
        }
        let strong = pool_pages(names.all);
        let soft = pool_pages(names.weak);
        let unpinned = pool_pages(&unpinned);
        // (No name or descriptor reaches a parking page.)
        let reached = |off: u64| {
            off < POOL_SIZE
                && (holds(&strong, off)
                    || holds(&soft, off)
                    || holds(&unpinned, off)
                    || pins.contains(&off))
        };
        let wait = (l.rode.iter())
            .filter(|r| r.1.iter().any(|&off| reached(off)))
            .map(|r| r.0)
            .max();
        let before: Vec<u64> = l.binds.keys().copied().collect();
        self.hold.later.wait = wait.unwrap_or(0);
        let mut must = false;
        for off in before {
            if reached(off) {
                self.apply(off);
                must = true;
                stat(1, 1);
                stat(2, u64::from(!holds(&strong, off)));
            }
        }
        must |= (queued.iter()).any(|&off| !self.bound.at.contains_key(&off) || reached(off));
        // This release's own that nothing in it reaches.
        let mut put = 0;
        for off in queued {
            if !self.bound.at.contains_key(&off) || reached(off) {
                continue;
            }
            let n = self.hold.later.binds.len();
            let full = n >= CAP;
            if full || (must && self.old_unread(off) && (off < POOL_SIZE || n >= CAP / 2)) {
                self.hold.later.riding.push(off);
                must |= full;
            } else {
                self.put_off_one(off);
                put += 1;
            }
        }
        stat(0, put);
        // Of those before, what may go with a flush made anyway, or what is old.
        let l = &self.hold.later;
        let (frame, park) = (self.hold.frame, l.binds.len() >= CAP / 2);
        let go: Vec<u64> = (l.binds.iter())
            .filter(|&(&off, _)| off < POOL_SIZE || (must && park))
            .filter(|&(&off, _)| self.old_unread(off))
            .map(|(&off, _)| off)
            .collect();
        let old = |off: &u64| {
            let since = self.hold.later.binds[off].1;
            frame.wrapping_sub(since) as i32 >= AGE as i32
        };
        if must || go.iter().any(old) {
            stat(if must { 3 } else { 4 }, go.len() as u64);
            for off in go {
                self.apply(off);
                self.hold.later.riding.push(off);
            }
        }
        self.anchor_all();
        STATS[8].fetch_max(self.hold.later.binds.len() as u64, Relaxed);
        if put > 0 && !self.queue.before.keys().any(|&off| self.changes_page(off)) {
            stat(7, 1);
        }
    }

    /// Whether nothing reads what the card shows at `off` any more.
    fn old_unread(&self, off: u64) -> bool {
        let shows = match self.queue.before.get(&off) {
            Some(was) => was.is_some(),
            None => self.hold.is_held(off),
        };
        !shows || !self.waits(off)
    }

    /// Whether a remap of `off` has to wait: for work that may read the old
    /// bytes (as [`remap_waits`](Self::remap_waits) judges it, by what the card
    /// had done when the release began) or for a copy-back.
    fn waits(&self, off: u64) -> bool {
        let r = self.readers_at(off);
        let need = if r.gone && self.hold.exact_wait {
            r.exact
        } else {
            r.all
        };
        let done = self.hold.lanes.done;
        need[0] > done[0] || need[1] > done[1] || self.hold.copied.contains_key(&off)
    }

    /// Puts off the queued bind of `off`, whose page then is as if the title had
    /// unmapped it alone.
    fn put_off_one(&mut self, off: u64) {
        let Some(&b) = self.bound.at.get(&off) else {
            return;
        };
        let was = self.queue.before.remove(&off).flatten();
        self.queue.cut(off);
        self.bound.set(off, None);
        if let Some(was) = was {
            let r = self.readers_at(off);
            self.hold.frozen.entry(off).or_insert(r);
            self.hold.keep(off, was);
        }
        let frame = self.hold.frame;
        self.hold.later.binds.insert(off, (b, frame));
    }

    /// The bind put off at `off` joins the queued batch.
    fn apply(&mut self, off: u64) {
        if let Some((b, _)) = self.hold.later.binds.remove(&off) {
            self.bind(&[Bind {
                va: POOL_BASE + off,
                to: Some(b),
            }]);
        }
    }

    /// Sees to it that copies find each backing whose bind is put off
    /// (module notes).
    fn anchor_all(&mut self) {
        loop {
            // (A bind that goes takes the held one at its address, which may be
            // the anchor of another.)
            let homeless: Vec<u64> = (self.hold.later.binds.iter())
                .filter(|(_, (b, _))| !self.bound.by.contains_key(b))
                .filter(|(_, (b, _))| self.hold.shows(*b).is_none())
                .map(|(&off, _)| off)
                .collect();
            if homeless.is_empty() {
                break;
            }
            stat(5, homeless.len() as u64);
            for off in homeless {
                self.apply(off);
                self.hold.later.riding.push(off);
            }
        }
        let mut anchors = std::mem::take(&mut self.hold.later.anchors);
        anchors.clear();
        for (b, _) in self.hold.later.binds.values() {
            if !self.bound.by.contains_key(b)
                && let Some(at) = self.hold.shows(*b)
            {
                anchors.insert(*b, at);
            }
        }
        let l = &mut self.hold.later;
        l.anchored.clear();
        l.anchored.extend(anchors.values().copied());
        l.anchors = anchors;
    }

    /// The release's own binds went out, the last as value `value`.
    pub fn rode(&mut self, value: u64) {
        let l = &mut self.hold.later;
        if !l.riding.is_empty() {
            let pages = std::mem::take(&mut l.riding);
            l.rode.push((value, pages));
        }
    }

    /// Whether the pruned batch may be split ([`split_waiting`](Self::split_waiting)).
    pub fn splits(&self) -> bool {
        self.hold.later.split && self.remap && !self.alone()
    }

    /// Splits the pruned batch if that is worth it (module notes): the queue
    /// keeps what waits for nothing, and [`take_second`](Self::take_second)
    /// brings the rest. `pinned` is asked by title address. After the unpin
    /// log's stamps.
    pub fn split_waiting(&mut self, pinned: &dyn Fn(u64) -> bool) {
        if !self.splits() {
            return;
        }
        let (wait, free): (Vec<_>, Vec<_>) = self.remapped.iter().partition(|&&(off, _)| {
            self.waits(off)
                || (off < POOL_SIZE
                    && !self.hold.frozen.contains_key(&off)
                    && pinned(POOL_BASE + off))
        });
        if wait.is_empty() || self.queue.runs.len() < SPLIT_RUNS {
            return;
        }
        let mut second = BindQueue::default();
        let mut first = std::mem::take(&mut self.queue);
        for &(off, _) in &wait {
            let (memory, at) = self.shown_by(self.bound.at.get(&off).copied(), off);
            first.cut(off);
            second.set(off, memory, at);
        }
        if first.runs.len() < SPLIT_RUNS {
            // As one: back in with them.
            for &(off, _) in &wait {
                let (memory, at) = self.shown_by(self.bound.at.get(&off).copied(), off);
                first.set(off, memory, at);
            }
            self.queue = first;
            return;
        }
        stat(9, 1);
        stat(10, first.runs.values().map(|r| r.size / PAGE).sum());
        stat(11, wait.len() as u64);
        self.queue = first;
        self.remap = !free.is_empty();
        self.remapped = free;
        self.hold.later.second = Some((second, wait));
    }

    /// Queues the second part of a split batch, once the first is sent; whether
    /// there is one.
    pub fn take_second(&mut self) -> bool {
        let Some((queue, remapped)) = self.hold.later.second.take() else {
            return false;
        };
        self.queue = queue;
        self.remapped = remapped;
        self.remap = true;
        true
    }
}

#[cfg(test)]
mod tests;
