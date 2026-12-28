//! A worn pool over the real page table, cold scan, bind queue and placement.

use std::collections::{HashMap, HashSet, VecDeque};

use ash::vk::{self, Handle};
use victory_mem::{Backing, Range, SectionId};

use super::super::{BindQueue, plan_block_frees};
use super::*;

const A: u64 = 1 << 34;
const BLOCK: u32 = 64;
/// The title's pages, the reclaim's reserve and what it refills the free list
/// to, and what counts as a burst; [`Title::part`] of each.
const PAGES: u32 = 170_000;
const LOW: usize = 2048;
const HIGH: usize = 4096;
const BURST: usize = 512;

fn p(page: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1),
        page,
    }
}

/// What a drive asked of its pool, to ask it of another.
enum Ask {
    Back(Vec<PhysPage>, Vec<u32>),
    /// Pages freed with the next step but one.
    Free(Vec<PhysPage>),
}

/// How pages are placed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum How {
    /// The longest stretches for bursts, the fullest block for the rest.
    Old,
    /// By rows, bursts alone.
    Bursts,
    /// By rows.
    Rows,
}

/// What the title is like.
#[derive(Clone, Copy, Debug)]
struct Title {
    /// Most pages of a small, a middling and a large resource, and how many in
    /// ten are small and middling.
    sizes: [u64; 3],
    small: u64,
    middling: u64,
    /// One resource in this many is seen from everywhere for a while.
    shared: u64,
    /// One part in this many of the whole game's size.
    part: usize,
}

#[derive(Debug, Default, Clone, Copy)]
struct Got {
    bursts: usize,
    pages: usize,
    runs: usize,
    /// Runs if every row of addresses got a stretch of its own.
    floor: usize,
    most_runs: usize,
    blocks: usize,
    /// Blocks, added up over the steps.
    block_steps: usize,
    steps: usize,
    /// Pages backed in all, and those that the reclaim had taken lately.
    backed: usize,
    rebacked: usize,
}

struct Pool {
    free: Vec<Vec<u32>>,
    gone: Vec<usize>,
    part: usize,
}

impl Pool {
    fn count(&self) -> usize {
        self.free.iter().map(Vec::len).sum()
    }

    fn grow(&mut self) {
        let all: Vec<u32> = (0..BLOCK).rev().collect();
        match self.gone.pop() {
            Some(i) => self.free[i] = all,
            None => self.free.push(all),
        }
    }

    fn back(&mut self, lens: &[u32], how: How) -> Vec<Backing> {
        let n = lens.iter().sum::<u32>() as usize;
        let rows = how == How::Rows || (how == How::Bursts && n >= extents::MIN);
        while rows && self.count() < n {
            self.grow();
        }
        let plan = if rows {
            plan(&self.free, lens)
        } else if n >= extents::MIN {
            extents::plan(&self.free, n)
        } else {
            Vec::new()
        };
        let mut out: Vec<Backing> = Vec::new();
        for e in &plan {
            extents::take(&mut self.free, std::slice::from_ref(e));
            out.extend((e.start..e.start + e.len).map(|page| Backing {
                block: e.block,
                page,
            }));
        }
        while out.len() < n {
            let fullest = (0..self.free.len())
                .filter(|&b| !self.free[b].is_empty())
                .min_by_key(|&b| self.free[b].len());
            let Some(b) = fullest else {
                self.grow();
                continue;
            };
            while out.len() < n
                && let Some(page) = self.free[b].pop()
            {
                out.push(Backing {
                    block: b as u32,
                    page,
                });
            }
        }
        out
    }

    fn give(&mut self, backs: &[Backing]) {
        for b in backs {
            let v = &mut self.free[b.block as usize];
            let at = v.partition_point(|&q| q > b.page);
            assert_ne!(v.get(at), Some(&b.page));
            v.insert(at, b.page);
        }
        let empty: Vec<bool> = self.free.iter().map(|v| v.len() == 64).collect();
        for i in plan_block_frees(self.count(), &empty, LOW / self.part).0 {
            self.free[i].clear();
            self.gone.push(i);
        }
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// A drive through a city of `PLACES` places: resources of neighbouring places
/// lie mixed in the title's addresses, as its own heaps are worn too. Pages are
/// named a few at a time as places come near, and thousands at once at a cut.
fn drive(how: How, title: Title, steps: u32, seed: u64) -> (Got, Vec<Ask>) {
    let mut asked = Vec::new();
    const PLACES: u64 = 400;
    const NEAR: u64 = 90;
    let mut rng = Rng(seed);
    let table = PageTable::new(Range::new(A, 1 << 35));
    table.set_recall_frames(600);
    // (first page, pages) of each resource by place.
    let mut places: Vec<Vec<(u32, u32)>> = vec![Vec::new(); PLACES as usize];
    let mut shared: Vec<(u32, u32)> = Vec::new();
    let mut next = 0u32;
    while next < PAGES / title.part as u32 {
        let size = match rng.below(10) {
            k if k < title.small => 1 + rng.below(title.sizes[0]),
            k if k < title.small + title.middling => 1 + rng.below(title.sizes[1]),
            _ => 1 + rng.below(title.sizes[2]),
        } as u32;
        let res = (next, size);
        if rng.below(title.shared) == 0 {
            shared.push(res);
        } else {
            places[rng.below(PLACES) as usize].push(res);
        }
        next += size + u32::from(rng.below(2) == 0);
    }
    for i in 0..next {
        table.map(A + u64::from(i) * PAGE, p(i));
    }
    let mut pool = Pool {
        free: Vec::new(),
        gone: Vec::new(),
        part: title.part,
    };
    let mut got = Got::default();
    // Freed with the next step but one, as at a release's epoch.
    let mut later: VecDeque<Vec<Backing>> = VecDeque::from([Vec::new(), Vec::new()]);
    let mut kept: VecDeque<PhysPage> = VecDeque::new();
    let mut scan_frames = 0;
    let mut taken: HashMap<PhysPage, u32> = HashMap::new();
    let mut at = 0u64;
    let mut ready: HashSet<u64> = HashSet::new();
    let name = |table: &PageTable, r: (u32, u32)| {
        table.name(Range::new(A + u64::from(r.0) * PAGE, u64::from(r.1) * PAGE));
    };
    for step in 0..steps {
        // Eight frames.
        let frame = 10_000 + step * 8;
        table.start_frame(frame);
        pool.give(&later.pop_front().unwrap());
        // A cut every six seconds or so, else on by a place now and then.
        let cut = step % 25 == 0;
        if cut {
            at = rng.below(PLACES);
        } else if step % 3 == 0 {
            at = (at + 1) % PLACES;
        }
        let near: Vec<u64> = (0..NEAR).map(|i| (at + i) % PLACES).collect();
        if cut {
            // The middle of the new view at once, the rest as it streams in.
            ready = near[..9].iter().copied().collect();
        }
        for &n in &near {
            if ready.contains(&n) {
                for &r in &places[n as usize] {
                    // (Not every resource is drawn all the time.)
                    if (u64::from(r.0) / 7 + u64::from(step) / 40) % 5 != 0 {
                        name(&table, r);
                    }
                }
            }
        }
        let some = shared.len() / 8;
        for i in 0..some {
            name(&table, shared[(i + step as usize * 3) % shared.len()]);
        }
        let mut releases = vec![table.take_newly_named(frame).back];
        // Then a few resources a release.
        let coming: Vec<u64> = near
            .iter()
            .copied()
            .filter(|n| !ready.contains(n))
            .collect();
        for n in coming.into_iter().take(4) {
            ready.insert(n);
            for some in places[n as usize].chunks(3) {
                for &r in some {
                    name(&table, r);
                }
                releases.push(table.take_newly_named(frame).back);
            }
        }
        for back in releases.into_iter().filter(|b| !b.is_empty()) {
            let mut recalled = Vec::new();
            for pg in &back {
                if let Some(when) = taken.remove(pg)
                    && frame - when <= 600
                {
                    recalled.push(*pg);
                }
            }
            table.note_recalled(&recalled, frame);
            let lens = of(&table, &back);
            let to = pool.back(&lens, how);
            asked.push(Ask::Back(back.clone(), lens));
            assert_eq!(to.iter().collect::<HashSet<_>>().len(), back.len());
            table.take_binds();
            let set: Vec<(PhysPage, Backing)> = back.iter().copied().zip(to).collect();
            table.set_backings_many(&set, |_, _, ok| assert!(ok));
            let mut q = BindQueue::default();
            let mut addresses = BindQueue::default();
            for b in table.take_binds() {
                let to = b.to.expect("backed just now");
                let memory = vk::DeviceMemory::from_raw(u64::from(to.block) + 1);
                q.set(b.va, memory, u64::from(to.page) * PAGE);
                addresses.set(b.va, vk::DeviceMemory::null(), b.va);
            }
            if step < steps / 3 {
                continue;
            }
            got.backed += back.len();
            got.rebacked += recalled.len();
            if back.len() >= BURST / title.part {
                got.bursts += 1;
                got.pages += back.len();
                got.runs += q.runs.len();
                got.floor += addresses.runs.len();
                got.most_runs = got.most_runs.max(q.runs.len());
            }
        }
        let blocks = pool.free.len() - pool.gone.len();
        got.blocks = got.blocks.max(blocks);
        if step >= steps / 3 {
            got.block_steps += blocks;
            got.steps += 1;
        }
        // The reclaim.
        let owed: usize = later.iter().map(Vec::len).sum();
        let free = pool.count() + owed;
        let mut freed = Vec::new();
        if free < LOW / title.part && kept.is_empty() {
            let want = HIGH / title.part - free;
            let frames = 60;
            let found = table.cold(frame, frames, want);
            kept = found.into();
            scan_frames = frames;
        }
        if free >= HIGH / title.part {
            kept.clear();
        }
        let chunk: Vec<PhysPage> = kept.drain(..kept.len().min(1024)).collect();
        let still = table.still_cold(&chunk, frame, scan_frames);
        asked.push(Ask::Free(still.clone()));
        for (pg, b) in table.clear_backing(&still) {
            taken.insert(pg, frame);
            freed.push(b);
        }
        table.take_binds();
        later.push_back(freed);
    }
    (got, asked)
}

/// The pool's part of a drive again: `[runs of the bursts, most runs, blocks
/// added up over the steps, most blocks]`. The same pages come and go at the
/// same time whatever `how`.
fn replay(asked: &[Ask], how: How, part: usize) -> [usize; 4] {
    let mut pool = Pool {
        free: Vec::new(),
        gone: Vec::new(),
        part,
    };
    let mut later: VecDeque<Vec<Backing>> = VecDeque::from([Vec::new()]);
    let mut at: HashMap<PhysPage, Backing> = HashMap::new();
    let steps = asked.iter().filter(|a| matches!(a, Ask::Free(_))).count();
    let (mut step, mut out) = (0, [0; 4]);
    for ask in asked {
        match ask {
            Ask::Back(pages, lens) => {
                let to = pool.back(lens, how);
                let mut runs = 0;
                let mut row = to.as_slice();
                for &n in lens {
                    let (this, rest) = row.split_at(n as usize);
                    runs += this
                        .chunk_by(|a, b| (a.block, a.page + 1) == (b.block, b.page))
                        .count();
                    row = rest;
                }
                if pages.len() >= BURST / part && step >= steps / 3 {
                    out[0] += runs;
                    out[1] = out[1].max(runs);
                }
                at.extend(pages.iter().copied().zip(to));
            }
            Ask::Free(pages) => {
                let blocks = pool.free.len() - pool.gone.len();
                out[2] += blocks;
                out[3] = out[3].max(blocks);
                later.push_back(pages.iter().map(|p| at.remove(p).unwrap()).collect());
                pool.give(&later.pop_front().unwrap());
                step += 1;
            }
        }
    }
    out
}

const TITLES: [(&str, Title); 3] = [
    (
        "small resources",
        Title {
            sizes: [2, 6, 24],
            small: 6,
            middling: 3,
            shared: 12,
            part: 1,
        },
    ),
    (
        "mixed resources",
        Title {
            sizes: [4, 16, 64],
            small: 6,
            middling: 3,
            shared: 12,
            part: 1,
        },
    ),
    (
        "large resources",
        Title {
            sizes: [8, 32, 128],
            small: 4,
            middling: 4,
            shared: 12,
            part: 1,
        },
    ),
];

/// [`drive`] for `seeds` seeds, added up (the most of the peaks).
fn drives(how: How, title: Title, steps: u32, seeds: u64) -> Got {
    let all: Vec<Got> = std::thread::scope(|s| {
        let runs: Vec<_> = (1..=seeds)
            .map(|k| s.spawn(move || drive(how, title, steps, k * 0x9E37_79B9).0))
            .collect();
        runs.into_iter().map(|r| r.join().unwrap()).collect()
    });
    let mut sum = Got::default();
    for g in all {
        sum.bursts += g.bursts;
        sum.pages += g.pages;
        sum.runs += g.runs;
        sum.floor += g.floor;
        sum.most_runs = sum.most_runs.max(g.most_runs);
        sum.blocks = sum.blocks.max(g.blocks);
        sum.block_steps += g.block_steps;
        sum.steps += g.steps;
        sum.backed += g.backed;
        sum.rebacked += g.rebacked;
    }
    sum
}

#[test]
#[ignore]
fn vk_cpu_w17b_worn_pool_bench() {
    // `W17B_TITLE`: one title alone, so that several can run side by side.
    let only = std::env::var("W17B_TITLE").unwrap_or_default();
    for (name, title) in TITLES.into_iter().filter(|t| t.0.starts_with(&only)) {
        for how in [How::Old, How::Bursts, How::Rows] {
            let g = drives(how, title, 1500, 5);
            eprintln!(
                "{name:16} {how:?}: {} bursts of {}, pages a run {:.2} (addresses alone \
                 {:.2}), runs a burst {} most {}, blocks {:.0} most {}, backed {}, came back {}",
                g.bursts,
                g.pages / g.bursts.max(1),
                g.pages as f64 / g.runs.max(1) as f64,
                g.pages as f64 / g.floor.max(1) as f64,
                g.runs / g.bursts.max(1),
                g.most_runs,
                g.block_steps as f64 / g.steps.max(1) as f64,
                g.blocks,
                g.backed,
                g.rebacked,
            );
        }
    }
}

/// The same pages through each way to place them: what the pool holds.
#[test]
#[ignore]
fn vk_cpu_w17b_same_drive_blocks_bench() {
    let only = std::env::var("W17B_TITLE").unwrap_or_default();
    for (name, title) in TITLES.into_iter().filter(|t| t.0.starts_with(&only)) {
        std::thread::scope(|s| {
            for k in 1..=5u64 {
                s.spawn(move || {
                    let (_, asked) = drive(How::Old, title, 1500, k * 0x9E37_79B9);
                    let got =
                        [How::Old, How::Bursts, How::Rows].map(|h| replay(&asked, h, title.part));
                    eprintln!(
                        "{name} {k}: [runs, most, block steps, most blocks] old {:?} bursts {:?} \
                         rows {:?}",
                        got[0], got[1], got[2]
                    );
                });
            }
        });
    }
}

/// What placing one page and a burst costs the release, in a pool of 2,000
/// blocks with 4,000 free pages strewn about.
#[test]
#[ignore]
fn vk_cpu_w17b_plan_cost_bench() {
    let mut rng = Rng(77);
    let mut free: Vec<Vec<u32>> = vec![Vec::new(); 2000];
    for _ in 0..1800 {
        let v = &mut free[rng.below(2000) as usize];
        let (at, n) = (rng.below(60) as u32, 1 + rng.below(4) as u32);
        v.extend(at..at + n);
        v.sort_unstable_by_key(|&p| std::cmp::Reverse(p));
        v.dedup();
    }
    let n: usize = free.iter().map(Vec::len).sum();
    let mut burst = Vec::new();
    while burst.iter().sum::<u32>() < 2600 {
        burst.push(1 + rng.below(4) as u32);
    }
    for (what, rows) in [("1 page", vec![1]), ("2,600 pages", burst)] {
        let mut best = std::time::Duration::MAX;
        for _ in 0..200 {
            let t = std::time::Instant::now();
            std::hint::black_box(plan(std::hint::black_box(&free), &rows));
            best = best.min(t.elapsed());
        }
        let mut old = std::time::Duration::MAX;
        for _ in 0..200 {
            let t = std::time::Instant::now();
            let order: std::collections::BinaryHeap<_> = (std::hint::black_box(&free).iter())
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .map(|(i, v)| std::cmp::Reverse((v.len(), i)))
                .collect();
            std::hint::black_box(order);
            old = old.min(t.elapsed());
        }
        eprintln!("{what} of {n} free: {best:?} (the old order of blocks {old:?})");
    }
}

/// Every page gets one free page, whatever the rows and the holes.
#[test]
fn vk_cpu_w17b_rows_get_free_pages_once_and_in_order() {
    let mut rng = Rng(5);
    for _ in 0..300 {
        let free: Vec<Vec<u32>> = (0..1 + rng.below(12))
            .map(|_| {
                let odds = 1 + rng.below(4);
                (0..BLOCK).rev().filter(|_| rng.below(4) < odds).collect()
            })
            .collect();
        let mut room = free.iter().map(Vec::len).sum::<usize>() as u32;
        let mut rows = Vec::new();
        while room > 0 && rng.below(40) != 0 {
            let n = (1 + rng.below(90) as u32).min(room);
            room -= n;
            rows.push(n);
        }
        let got = plan(&free, &rows);
        assert_eq!(got.iter().map(|e| e.len).sum::<u32>(), rows.iter().sum());
        let mut left = free.clone();
        for e in &got {
            let pages: Vec<u32> = (e.start..e.start + e.len).rev().collect();
            let v = &left[e.block as usize];
            let at = v.partition_point(|&p| p >= e.start + e.len);
            assert_eq!(v[at..at + pages.len()], pages, "all free");
            extents::take(&mut left, std::slice::from_ref(e));
        }
        // No stretch lies across the end of a row.
        let mut ends = HashSet::new();
        let mut at = 0;
        for e in &got {
            at += e.len;
            ends.insert(at);
        }
        let mut at = 0;
        assert!(rows.iter().all(|n| {
            at += n;
            ends.contains(&at)
        }));
    }
}

#[test]
fn vk_cpu_w17b_a_row_takes_the_shortest_stretch_that_holds_it() {
    let desc =
        |r: &[(u32, u32)]| -> Vec<u32> { r.iter().rev().flat_map(|r| (r.0..r.1).rev()).collect() };
    let free = [
        desc(&[(0, 8)]),
        desc(&[(3, 4), (10, 13)]),
        desc(&[(1, 2), (20, 23), (40, 44)]),
    ];
    let ext = |block, start, len| Extent { block, start, len };
    // The fuller block's of two that fit; a page alone leaves the rest whole.
    assert_eq!(plan(&free, &[3]), [ext(1, 10, 3)]);
    assert_eq!(plan(&free, &[1, 4]), [ext(1, 3, 1), ext(2, 40, 4)]);
    // None holds nine: the longest, and a hole for the last.
    assert_eq!(
        plan(&free, &[1, 9]),
        [ext(2, 1, 1), ext(0, 0, 8), ext(1, 3, 1)]
    );
}

#[test]
fn vk_cpu_w17b_rows_are_pages_next_to_each_other_at_any_address() {
    let table = PageTable::new(Range::new(A, 1 << 30));
    let map = |at: u64, page| {
        table.map(A + at * PAGE, p(page));
    };
    for i in 0..3 {
        map(i, i as u32);
    }
    map(5, 3);
    map(6, 9);
    // Page 4 has its own address and one behind page 9.
    map(20, 4);
    map(7, 4);
    assert_eq!(of(&table, &[0, 1, 2, 3, 9, 4].map(p)), [3, 3]);
    assert_eq!(of(&table, &[0, 2, 1].map(p)), [1, 1, 1]);
    assert_eq!(of(&table, &[p(0)]), [1]);
    assert!(of(&table, &[]).is_empty());
}

/// The worn pool of the binds above 1,024 runs (runs 3023 to 3025: 1.7 to 2.0
/// pages a run), and the same without them.
#[test]
fn vk_cpu_w17b_bursts_in_a_worn_pool_have_few_more_runs_than_rows() {
    let title = Title {
        part: 8,
        ..TITLES[0].1
    };
    let [old, new] = [How::Old, How::Rows].map(|how| drives(how, title, 300, 2));
    let a_run = |g: &Got| g.pages as f64 / g.runs as f64;
    assert!(old.bursts > 5 && new.bursts > 5, "{old:?} {new:?}");
    assert!(a_run(&new) > 1.2 * a_run(&old), "{old:?} {new:?}");
    assert!(new.runs * 100 <= new.floor * 110, "{new:?}");
    // The same pages, placed either way: no more blocks.
    let (_, asked) = drive(How::Old, title, 300, 9);
    let [old, new] = [How::Old, How::Rows].map(|how| replay(&asked, how, title.part));
    assert!(new[0] * 5 < old[0] * 4, "runs: {old:?} {new:?}");
    assert!(
        new[3] <= old[3] && new[2] * 100 <= old[2] * 101,
        "{old:?} {new:?}"
    );
}
