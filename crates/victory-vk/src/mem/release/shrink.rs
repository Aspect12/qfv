//! `VICTORY_VK_SPARSE_SHRINK` (on; `=0` / `off`): the sparse pool gives card
//! memory back when the card is short of it.
//!
//! # Why
//! The budget's reclaim (`reclaim_cold`) keeps the pool's free list filled:
//! it runs only while that holds less than its reserve (128 MiB) and refills
//! it to twice that. It bounds the pool's growth and never makes it smaller.
//! In a 50-minute city session the pool went from 2,150 MB to 3,540 MB in the
//! cutscenes and stayed there with the card 600 MB over its budget: 8 blocks
//! were freed in 10 s, since the free backings lay about in blocks that other
//! pages kept, and with 128 MiB of those the reclaim never looked further.
//! (`VICTORY_VK_RECLAIM_PRESSURE_DRAIN` looks further, on cards of up to
//! 13 GiB alone.)
//!
//! # How
//! When the reclaim has nothing to do and the card is over the high mark, the
//! pool is scanned by block (`PageTable::shrink_scan`): blocks whose every
//! page is cold are reclaimed whole and go back to the driver at the release's
//! epoch (`SparsePool::reclaim_and_free`). From 95 % of the budget the cold
//! pages of blocks with few pages in use go too: `SparsePool::back` hands out
//! the fullest block's backings first, so what comes back leaves the thin
//! block, which then empties.
//!
//! The pages go through the reclaim's own path ([`Engine::reclaim_pages`]):
//! cold, unpinned, the CPU's, each checked again under the page table's lock,
//! zero-bound in this release and freed at its epoch.
//!
//! What that cannot take: a block held by a page that is pinned, the card's, or
//! named every frame. The 10 s line counts those by cause (`held=`).
//!
//! # Packing (`VICTORY_VK_SPARSE_COMPACT`, on; `=0` / `off`)
//! Those are most blocks: with a quarter of the pages in use all the time and
//! no order among them, next to none is ever cold whole, and the pool keeps
//! what its busiest scene needed. (Size of a block is all it takes to see it:
//! the same drive held 4.5 GB in 16 MiB blocks and 2.7 in 4 MiB ones, runs 2427
//! and 2430.) So from 95 % of the budget:
//!
//! - pages cold for long go from *any* block, up to 512 MiB of free backings;
//! - the live pages of the thinnest blocks move into the holes, 4 MiB a time
//!   ([`compact`]): rebound to their new backings and copied there on the card
//!   ahead of the release's lists (`victory_mem::page::compact`). Blocks that
//!   are empty then go back to the driver as above.
//!
//! It stops where the free list is what the reclaim keeps in hand anyway
//! (256 MiB, 128 at the budget), so it never makes the reclaim take a page.
//! A page of the card's stays, and its block with it. The bind of a release
//! that moves pages waits for all the card has to do, as one that rebinds a
//! pinned page does.
//!
//! The copies are in the release's prelude. Later work of the other queue waits
//! for a prelude that wrote memory (`submit::prep_wait_on`); without that wait,
//! and with two queues, nothing is moved. Work handed out earlier, on either
//! queue, is what the bind waits for.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use victory_mem::page::compact::{CompactPlan, CompactRule};
use victory_mem::page::shrink::{ShrinkBlocks, ShrinkRule};
use victory_mem::{Backing, Engine, PAGE, PhysPage, Watermarks};

use super::scan::{Slot, Taken};
use crate::device::Device;
use crate::mem::VramPressure;
use crate::mem::sparse::{SparsePool, block_pages};

/// Pages a frame (8 MiB): their zero binds are ~0.4 ms.
const CHUNK: usize = 128;
/// Frames a scan's pages are good for.
const SCAN_FRAMES: u32 = 120;
/// Frames a chunk waits for a release that remaps anyway (`reclaim_chunk`).
const RIDE_FRAMES: u32 = 8;
/// Thinning stops when the free list holds this much.
const FREE_MAX: u64 = 512 << 20;
/// Most a scan takes.
const SCAN_MAX: u64 = 512 << 20;
/// Pages moved at a time (4 MiB): two binds each.
const MOVE_CHUNK: usize = 64;
/// Most blocks a plan empties (128 MiB).
const PLAN_BLOCKS: usize = 32;

fn compact_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_SPARSE_COMPACT").map_or(true, |v| {
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
    })
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_SPARSE_SHRINK").map_or(true, |v| {
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
    })
}

/// How full the card is: usage per mille of the budget, and the bytes over
/// the low mark once it is over the high one (else 0).
fn card(dev: &Device, marks: &Watermarks) -> (u64, u64) {
    #[cfg(test)]
    if let Some(c) = *tests::CARD.lock().unwrap_or_else(PoisonError::into_inner) {
        return c;
    }
    let b = crate::mem::budget_fast(dev);
    (crate::mem::fill_permille(&b), b.headroom(marks).pressure)
}

/// What a scan may take with the card at `fill` per mille of its budget and
/// `over` bytes to give back; `cold`: the reclaim's own cold age. `None`: the
/// card has room.
fn rule(fill: u64, over: u64, pool_free: u64, cold: u32, compact: bool) -> Option<ShrinkRule> {
    if over == 0 {
        return None;
    }
    let pressure = VramPressure::from_permille(fill);
    // Pages just taken that come back cost a fill and a bind each; a card
    // over its budget costs every frame far more.
    let (frames, thin, deep) = match pressure {
        VramPressure::Normal => (cold.max(600), 0, None),
        VramPressure::High => (cold.max(120), 8, Some(cold.max(600))),
        VramPressure::Over => (cold, 16, Some(cold.max(240))),
    };
    Some(ShrinkRule {
        frames,
        limit: over.min(SCAN_MAX).div_ceil(PAGE) as usize,
        thin,
        deep: deep.filter(|_| compact),
        thin_limit: (FREE_MAX.saturating_sub(pool_free) / PAGE) as usize,
        spare_recalled: pressure < VramPressure::Over,
    })
}

/// The last scan's pages not taken yet.
struct Scan {
    pages: VecDeque<PhysPage>,
    /// The scan's frame and its cold age.
    frame: u32,
    frames: u32,
    /// The frame of the last chunk.
    chunk: u32,
}

static SCAN: Mutex<Scan> = Mutex::new(Scan {
    pages: VecDeque::new(),
    frame: 0,
    frames: 0,
    chunk: 0,
});

/// Since the last report: `[scans, pages found, pages freed, plans to pack,
/// blocks in them, pages moved]`.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// The last scan's blocks.
static BLOCKS: Mutex<Option<ShrinkBlocks>> = Mutex::new(None);

/// `on= scans= found= freed= blocks= pages= cold= held=<by pins>/<by the
/// card>/<by names> pack=<on> plans= emptied= moved=` for the 10 s line.
pub(super) fn take_report() -> String {
    let s: [u64; 6] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    let b = BLOCKS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .unwrap_or_default();
    format!(
        "on={} scans={} found={} freed={} blocks={} pages={} cold={} held={}/{}/{} \
         pack={} plans={} emptied={} moved={}",
        u8::from(on()),
        s[0],
        s[1],
        s[2],
        b.blocks,
        b.pages,
        b.cold,
        b.by_pin,
        b.by_card,
        b.by_name,
        u8::from(compact_on()),
        s[3],
        s[4],
        s[5]
    )
}

/// One release's part (under the submitter's lock): a chunk of the last
/// scan's pages, or a new scan. Returns the backings to free.
pub(super) fn step(
    engine: &Arc<Engine>,
    dev: &Device,
    frame: u32,
    pool_free: u64,
    marks: &Watermarks,
    cold: u32,
) -> Vec<(PhysPage, Backing)> {
    static NEXT_MS: AtomicU64 = AtomicU64::new(0);
    if !on() {
        return Vec::new();
    }
    let mut scan = SCAN.lock().unwrap_or_else(PoisonError::into_inner);
    if scan.pages.is_empty() {
        let now = crate::mem::grow_reserve::now_ms();
        let mut found = FOUND.take();
        if matches!(found, Taken::Idle) {
            if now < NEXT_MS.load(Ordering::Relaxed) {
                return Vec::new();
            }
            let (fill, over) = card(dev, marks);
            if let Some(rule) = rule(fill, over, pool_free, cold, compact_on() && ordered(dev)) {
                let engine = engine.clone();
                let tight = VramPressure::from_permille(fill) >= VramPressure::High;
                FOUND.start(super::scan::on(), move |walk| {
                    let (pages, blocks) = engine.shrink_scan(frame, rule, walk);
                    let found = pages.len();
                    Found {
                        pages,
                        blocks,
                        frame,
                        frames: rule.frames,
                        rest: super::scan::rest_ms(found, rule.limit, tight),
                    }
                });
                found = FOUND.take();
            }
        }
        let rest = match found {
            Taken::Running => return Vec::new(),
            Taken::Idle => 1000,
            Taken::Done(f) => scan.keep(f),
        };
        NEXT_MS.store(now + rest, Ordering::Relaxed);
    }
    scan.take(engine, frame)
}

/// What a scan found, with its frame, its cold age and how long the next one
/// waits (ms).
struct Found {
    pages: Vec<PhysPage>,
    blocks: ShrinkBlocks,
    frame: u32,
    frames: u32,
    rest: u64,
}

static FOUND: Slot<Found> = Slot::new();

/// Whether nothing of a later release can run ahead of this one's copies
/// ([module doc](self)).
fn ordered(dev: &Device) -> bool {
    dev.queues.graphics == dev.queues.compute || crate::submit::prep_wait_on()
}

/// A page's old and new backing. The bytes are to be copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Move {
    pub from: Backing,
    pub to: Backing,
}

/// The last plan's pages not moved yet, and the blocks it empties.
#[derive(Default)]
struct Packing {
    blocks: HashSet<u32>,
    pages: VecDeque<PhysPage>,
    /// The plan's frame and the last chunk's.
    frame: u32,
    chunk: u32,
    next_ms: u64,
}

static PACKING: Mutex<Option<Packing>> = Mutex::new(None);

/// A plan made (its frame and what it found).
static PLANNED: Slot<(u32, CompactPlan)> = Slot::new();

/// What a plan may do with the card at `fill` per mille of its budget and
/// `over` bytes to give back, and `free` free bytes in the pool.
fn pack_rule(fill: u64, over: u64, free: u64) -> Option<CompactRule> {
    let spare: u64 = match VramPressure::from_permille(fill) {
        VramPressure::Normal => return None,
        VramPressure::High => 256 << 20,
        VramPressure::Over => 128 << 20,
    };
    let per_block = block_pages();
    let bytes = u64::from(per_block) * PAGE;
    Some(CompactRule {
        per_block,
        free: (free / PAGE) as usize,
        spare: (spare / PAGE) as usize,
        fullest: per_block * 3 / 4,
        blocks: (over.div_ceil(bytes) as usize).min(PLAN_BLOCKS),
    })
}

/// One release's part of the packing (under the submitter's lock, after the
/// reclaim, before its new pages are backed): moves pages in the page table,
/// whose binds go with this release. The caller copies each move's bytes ahead
/// of the lists and hands `from` to `PageTable::end_move` once that is done.
/// The plan is a scan of every backed page: made beside the releases, as the
/// others ([`super::scan`]).
pub(super) fn compact(
    engine: &Arc<Engine>,
    pool: &Mutex<SparsePool>,
    dev: &Device,
    frame: u32,
    marks: &Watermarks,
) -> Vec<Move> {
    if !on() || !compact_on() || !ordered(dev) {
        return Vec::new();
    }
    let mut p = PACKING.lock().unwrap_or_else(PoisonError::into_inner);
    let p = p.get_or_insert_with(Packing::default);
    if p.pages.is_empty() {
        let now = crate::mem::grow_reserve::now_ms();
        let mut plan = PLANNED.take();
        if matches!(plan, Taken::Idle) {
            if now < p.next_ms {
                return Vec::new();
            }
            let (fill, over) = card(dev, marks);
            let free = super::lock_pool(pool).bytes().1;
            if let Some(rule) = pack_rule(fill, over, free).filter(|_| over > 0) {
                let engine = engine.clone();
                PLANNED.start(super::scan::on(), move |walk| {
                    (frame, engine.compact_plan(rule, walk))
                });
                plan = PLANNED.take();
            }
        }
        let found = match plan {
            Taken::Running => return Vec::new(),
            Taken::Idle => false,
            Taken::Done((at, plan)) => p.keep(at, plan),
        };
        p.next_ms = now + if found { 250 } else { 1000 };
    }
    p.take(
        engine,
        frame,
        |n, out| super::lock_pool(pool).take_outside(n, out),
        |back| super::lock_pool(pool).reclaim(back),
    )
}

impl Packing {
    /// Keeps a plan made in `frame`; whether there is a page to move.
    fn keep(&mut self, frame: u32, plan: CompactPlan) -> bool {
        STATS[3].fetch_add(1, Ordering::Relaxed);
        STATS[4].fetch_add(plan.blocks.len() as u64, Ordering::Relaxed);
        self.blocks = plan.blocks.into_iter().collect();
        self.pages = plan.pages.into();
        self.frame = frame;
        !self.pages.is_empty()
    }

    /// The next chunk, paced as [`Scan::take`]'s. `room(n, blocks)` gives up
    /// to `n` free backings outside `blocks`, `back` takes them again.
    fn take(
        &mut self,
        engine: &Engine,
        frame: u32,
        mut room: impl FnMut(usize, &HashSet<u32>) -> Vec<Backing>,
        mut back: impl FnMut(&[Backing]),
    ) -> Vec<Move> {
        if frame.wrapping_sub(self.frame) as i32 > SCAN_FRAMES as i32 {
            self.pages.clear();
        }
        let since = frame.wrapping_sub(self.chunk);
        if self.pages.is_empty() || since == 0 || (since < RIDE_FRAMES && !engine.remap_queued()) {
            return Vec::new();
        }
        self.chunk = frame;
        let n = MOVE_CHUNK.min(self.pages.len());
        let mut out = Vec::with_capacity(n);
        // From the same time a frame as the pages taken (`slice`).
        super::slice::SPENT.run(frame, super::slice::limit(), false, n, |k| {
            let k = k.min(self.pages.len());
            // As the plan saw them: some went, moved or became the card's since.
            let pages: Vec<(PhysPage, Backing)> = (self.pages.drain(..k))
                .filter_map(|p| Some((p, engine.movable(p, |b| self.blocks.contains(&b))?)))
                .collect();
            let to = room(pages.len(), &self.blocks);
            if to.len() < pages.len() {
                // The holes were taken: another plan.
                self.pages.clear();
            }
            let moves: Vec<(PhysPage, Backing, Backing)> = (pages.iter().zip(&to))
                .map(|(&(p, from), &to)| (p, from, to))
                .collect();
            let done = engine.pages.move_backings(&moves);
            let mut unused = Vec::new();
            for (&(_, from, to), done) in moves.iter().zip(done) {
                if done {
                    out.push(Move { from, to });
                } else {
                    unused.push(to);
                }
            }
            if !unused.is_empty() {
                back(&unused);
            }
        });
        STATS[5].fetch_add(out.len() as u64, Ordering::Relaxed);
        out
    }
}

impl Scan {
    /// Keeps what a scan found; how long the next one waits (ms).
    fn keep(&mut self, f: Found) -> u64 {
        *BLOCKS.lock().unwrap_or_else(PoisonError::into_inner) = Some(f.blocks);
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(f.pages.len() as u64, Ordering::Relaxed);
        self.pages = f.pages.into();
        self.frame = f.frame;
        self.frames = f.frames;
        f.rest
    }

    /// The next chunk, at most one a frame, with a release whose binds wait
    /// for the card's readers anyway or after [`RIDE_FRAMES`].
    fn take(&mut self, engine: &Engine, frame: u32) -> Vec<(PhysPage, Backing)> {
        if frame.wrapping_sub(self.frame) as i32 > SCAN_FRAMES as i32 {
            self.pages.clear();
        }
        let since = frame.wrapping_sub(self.chunk);
        if self.pages.is_empty() || since == 0 || (since < RIDE_FRAMES && !engine.remap_queued()) {
            return Vec::new();
        }
        // (One chunk a frame, and only with the card over the high mark: no
        // limit of `slice::frame_pages` holds there.)
        let n = CHUNK.min(self.pages.len());
        self.chunk = frame;
        let mut freed = Vec::new();
        super::slice::SPENT.run(frame, super::slice::limit(), true, n, |k| {
            let pages: Vec<PhysPage> = self.pages.drain(..k).collect();
            freed.extend(engine.reclaim_pages(frame, self.frames, &pages).0);
        });
        STATS[2].fetch_add(freed.len() as u64, Ordering::Relaxed);
        freed
    }
}

#[cfg(test)]
mod tests;
