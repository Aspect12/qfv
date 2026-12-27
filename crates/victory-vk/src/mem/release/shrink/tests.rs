use std::collections::HashSet;

use victory_mem::{ArenaId, Class, Home, Kind, Range, SectionId};

use super::*;
use crate::mem::release::tests::{RING, Rig, SECOND, pattern, recorded, same};
use crate::testkit::Kit;

/// What [`card`] says in a test: `(per mille of the budget, bytes over)`.
pub(super) static CARD: Mutex<Option<(u64, u64)>> = Mutex::new(None);

const MB: u64 = 1 << 20;

#[test]
fn vk_cpu_shrink_takes_more_the_shorter_the_card_is() {
    let r = |fill, over| rule(fill, over, 200 * MB, 30, true);
    assert_eq!(r(890, 0), None, "the card has room");
    let normal = r(920, 100 * MB).unwrap();
    assert_eq!((normal.frames, normal.thin, normal.limit), (600, 0, 1600));
    assert!(normal.spare_recalled && normal.deep.is_none());
    let high = r(970, 100 * MB).unwrap();
    assert_eq!((high.frames, high.thin, high.deep), (120, 8, Some(600)));
    let over = r(1032, 4096 * MB).unwrap();
    assert_eq!((over.frames, over.thin, over.deep), (30, 16, Some(240)));
    assert_eq!(over.limit as u64, SCAN_MAX / PAGE);
    assert!(!over.spare_recalled);
    // Thinning frees nothing at once: not past 512 MiB of free backings.
    assert_eq!(over.thin_limit as u64, 312 * MB / PAGE);
    assert_eq!(rule(1032, MB, 600 * MB, 30, true).unwrap().thin_limit, 0);
    // Without the packing the holes would be of no use.
    let alone = rule(1032, 4096 * MB, 200 * MB, 30, false).unwrap();
    assert_eq!(alone, ShrinkRule { deep: None, ..over });
}

#[test]
fn vk_cpu_pack_leaves_the_reclaim_what_it_keeps_in_hand() {
    let r = |fill, over, free| pack_rule(fill, over * MB, free * MB);
    assert_eq!(r(940, 100, 500), None);
    let block = u64::from(block_pages()) * PAGE / MB;
    let high = r(960, 100, 500).unwrap();
    assert_eq!((high.free as u64, high.spare as u64), (500 * 16, 256 * 16));
    assert_eq!(high.blocks as u64, 100u64.div_ceil(block));
    let over = r(1000, 4000, 500).unwrap();
    assert_eq!((over.spare as u64, over.blocks), (128 * 16, PLAN_BLOCKS));
}

/// `SparsePool`'s blocks and free lists alone: the fullest block's backings
/// first, whole empty blocks freed down to a cushion.
#[derive(Default)]
struct Blocks {
    free: Vec<Option<Vec<u32>>>,
}

impl Blocks {
    const N: usize = 64;

    fn back(&mut self) -> Backing {
        let at = (0..self.free.len())
            .filter(|&i| self.free[i].as_ref().is_some_and(|f| !f.is_empty()))
            .min_by_key(|&i| self.free[i].as_ref().unwrap().len());
        let at = at.unwrap_or_else(|| {
            let all = Some((0..Self::N as u32).rev().collect());
            match self.free.iter().position(Option::is_none) {
                Some(i) => {
                    self.free[i] = all;
                    i
                }
                None => {
                    self.free.push(all);
                    self.free.len() - 1
                }
            }
        });
        Backing {
            block: at as u32,
            page: self.free[at].as_mut().unwrap().pop().unwrap(),
        }
    }

    fn put(&mut self, freed: &[Backing]) {
        for b in freed {
            self.free[b.block as usize].as_mut().unwrap().push(b.page);
        }
    }

    fn take_outside(&mut self, n: usize, out: &HashSet<u32>) -> Vec<Backing> {
        let mut at: Vec<(usize, u32)> = (0..self.free.len() as u32)
            .filter(|i| !out.contains(i))
            .filter_map(|i| Some((self.free[i as usize].as_ref()?.len(), i)))
            .filter(|f| (1..Self::N).contains(&f.0))
            .collect();
        at.sort_unstable();
        let mut got = Vec::new();
        for (_, block) in at {
            let free = self.free[block as usize].as_mut().unwrap();
            while got.len() < n && !free.is_empty() {
                let page = free.pop().unwrap();
                got.push(Backing { block, page });
            }
        }
        got
    }

    fn reclaim(&mut self, freed: &[(PhysPage, Backing)], cushion: usize) {
        self.put(&freed.iter().map(|f| f.1).collect::<Vec<_>>());
        for i in 0..self.free.len() {
            let empty = self.free[i].as_ref().is_some_and(|f| f.len() == Self::N);
            if empty && self.free_pages() >= Self::N + cushion {
                self.free[i] = None;
            }
        }
    }

    fn free_pages(&self) -> usize {
        self.free.iter().flatten().map(Vec::len).sum()
    }

    fn held_mb(&self) -> u64 {
        (self.free.iter().flatten().count() * Self::N) as u64 * PAGE / MB
    }
}

/// The playtest's course, an eighth its size: a city that names 1,000 of its
/// 4,500 pages in every frame, another one of them each frame; a cutscene
/// that names 4,500 of its own meanwhile; and the city again. `(MB after the
/// city, at the cutscene's peak, 2,000 frames after it, and MB backed in those)`, with the
/// reclaim's
/// refill alone or with the shrink, the card short from the cutscene on. With
/// `pins`, one page in that many of the city's and the cutscene's is pinned by
/// a descriptor from the first time it is named; `pack`: and the live pages
/// of thin blocks move.
fn city_cutscene_city(shrink: bool, pack: bool, pins: Option<u64>) -> [u64; 4] {
    const A: u64 = 1 << 34;
    let window = Range::new(A, 1 << 30);
    let e = Engine::new(window);
    e.edit_ranges(|t| {
        t.insert(
            window,
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap()
    });
    let phys = |n: u64| PhysPage {
        section: SectionId(7),
        page: n as u32,
    };
    let page = |n: u64| Range::new(A + n * PAGE, 4);
    for n in 0..9000 {
        e.map(A + n * PAGE, phys(n));
    }
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) % n
    };
    let mut near: VecDeque<u64> = (0..1000).map(|_| rnd(4500)).collect();
    let mut blocks = Blocks::default();
    let mut scan = Scan {
        pages: VecDeque::new(),
        frame: 0,
        frames: 0,
        chunk: 0,
    };
    let (city, cut) = (3000u32, 200u32);
    let reserve = (16 * MB / PAGE) as usize;
    let mut out = [0; 4];
    let mut packing = Packing::default();
    let mut left: Vec<Backing> = Vec::new();
    let mut pinned: HashSet<u64> = HashSet::new();
    for f in 1..=city + cut + 2000 {
        near.pop_front();
        near.push_back(rnd(4500));
        let mut named: Vec<Range> = near.iter().copied().map(page).collect();
        if (city..city + cut).contains(&f) {
            let at = 4500 + u64::from((f - city) / 4) * 90;
            named.extend((at..at + 90).map(page));
        }
        for r in &named {
            let n = (r.start - A) / PAGE;
            if pins.is_some_and(|p| n % p == 0) && pinned.insert(n) {
                e.pin(*r);
            }
        }
        let plan = e.begin_submission(f, &named);
        let mut freed = plan.free;
        // `reclaim_cold`: over the high mark a dry free list is refilled,
        // and only then.
        if f > city && f % 15 == 0 && blocks.free_pages() < reserve {
            let want = 2 * reserve - blocks.free_pages();
            freed.extend(e.reclaim_sections(f, 30, want).0);
        } else if shrink && f > city {
            if scan.pages.is_empty() && f % 15 == 0 {
                let over = blocks.held_mb().saturating_sub(out[0] / 2) * MB;
                let free = blocks.free_pages() as u64 * PAGE;
                if let Some(r) = rule(1020, over, free, 30, pack) {
                    let (pages, blocks) = e.shrink_scan(f, r, victory_mem::Walk::Pieces);
                    scan.keep(Found {
                        pages,
                        blocks,
                        frame: f,
                        frames: r.frames,
                        rest: 250,
                    });
                }
            }
            freed.extend(scan.take(&e, f));
        }
        // The last moves' copies are done.
        e.pages.end_move(&left);
        blocks.put(&left);
        left.clear();
        if pack && f > city {
            if packing.pages.is_empty() && f % 15 == 0 {
                let r = CompactRule {
                    per_block: Blocks::N as u32,
                    free: blocks.free_pages(),
                    spare: reserve,
                    fullest: 48,
                    blocks: PLAN_BLOCKS,
                };
                packing.keep(f, e.compact_plan(r, victory_mem::Walk::Pieces));
            }
            let pool = std::cell::RefCell::new(&mut blocks);
            let moves = packing.take(
                &e,
                f,
                |n, out| pool.borrow_mut().take_outside(n, out),
                |back| pool.borrow_mut().put(back),
            );
            left.extend(moves.iter().map(|m| m.from));
        }
        let backed: Vec<_> = plan.back.iter().map(|&p| (p, blocks.back())).collect();
        if f >= city + cut {
            out[3] += backed.len() as u64;
        }
        e.backed_many(&backed);
        e.take_binds();
        blocks.reclaim(&freed, 0);
        if f == city {
            out[0] = blocks.held_mb();
        }
        out[1] = out[1].max(blocks.held_mb());
    }
    // Every page named in the last frame or pinned is backed, each by its own
    // backing.
    let now: HashSet<u64> = near.into_iter().chain(pinned).collect();
    let at: HashSet<Backing> = now
        .iter()
        .map(|&n| e.pages.backing(phys(n)).unwrap())
        .collect();
    assert_eq!(at.len(), now.len());
    out[2] = blocks.held_mb();
    out[3] = out[3] * PAGE / MB;
    out
}

#[test]
fn vk_cpu_shrink_undoes_the_cutscenes_ratchet() {
    let [city, peak, after, backed] = city_cutscene_city(false, false, None);
    eprintln!("refill alone: city {city} MB, peak {peak}, after {after}, {backed} MB backed");
    let [city, peak, less, backed] = city_cutscene_city(true, false, None);
    eprintln!("shrink: city {city} MB, peak {peak}, after {less}, {backed} MB backed");
    assert!(after > city * 9 / 10, "{after} MB kept without the shrink");
    assert!(less < after * 2 / 3, "{less} of {after} MB");
}

/// With one page in 40 pinned next to no block is ever cold whole: the shrink
/// alone gives little back, and moving those pages gives back the rest.
#[test]
fn vk_cpu_pack_empties_the_blocks_that_pins_hold() {
    let line = |what: &str, r: [u64; 4]| {
        let [city, peak, after, backed] = r;
        eprintln!("{what}: city {city} MB, peak {peak}, after {after}, {backed} MB backed");
        r
    };
    let refill = line("refill alone", city_cutscene_city(false, false, Some(40)));
    let shrink = line("shrink", city_cutscene_city(true, false, Some(40)));
    let pack = line("shrink and pack", city_cutscene_city(true, true, Some(40)));
    assert!(pack[2] < shrink[2] * 9 / 10, "{} of {}", pack[2], shrink[2]);
    assert!(pack[2] < refill[2] * 2 / 3, "{} of {}", pack[2], refill[2]);
}

/// The release's own path on the card: live pages leave thin blocks with
/// their bytes, whatever wrote those, and the blocks go back to the driver.
#[test]
fn vk_gpu_pack_moves_live_pages_with_their_bytes() {
    pack_moves_live_pages(false);
}

/// The same with zero binds held (`mem::sparse::hold`): those of the dropped
/// section and of the parking pages land late, and a backing that one still
/// shows is not handed out to a page that moves.
#[test]
fn vk_gpu_pack_moves_live_pages_while_zero_binds_are_held() {
    if crate::mem::sparse::hold::sparse_hold_on() {
        pack_moves_live_pages(true);
    }
}

fn pack_moves_live_pages(hold: bool) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            *CARD.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
    }
    let Some(k) = Kit::for_test() else { return };
    // 768 MiB, 192 blocks.
    const PAGES: u64 = 12288;
    let rig = Rig::new(k, 33, RING, true);
    rig.pool.lock().unwrap().set_hold(hold);
    let _reset = Reset;
    *PACKING.lock().unwrap_or_else(PoisonError::into_inner) = None;
    let held = |rig: &Rig| rig.pool.lock().unwrap().bytes();
    let before = held(&rig).0;
    let gone = SectionId(9033);
    // One page in 13 stays: some pinned, some named in every release.
    let stays = |i: u64| i % 13 == 0;
    for i in 0..PAGES {
        if stays(i) {
            rig.page_at(i, i as u32, (i % 250) as u8);
        } else {
            let p = PhysPage {
                section: gone,
                page: i as u32,
            };
            rig.bytes.put(p, pattern(1, PAGE as usize));
            rig.engine.map(rig.va(i), p);
        }
    }
    let live: Vec<u64> = (0..PAGES).filter(|&i| stays(i)).collect();
    let at = |i: u64| Range::new(rig.va(i), 0x40);
    let (pinned, named): (Vec<u64>, Vec<u64>) = live.iter().partition(|&&i| i % 2 == 0);
    let named = recorded(&named.iter().map(|&i| at(i)).collect::<Vec<_>>(), &[]);
    let release = |lists: &[&crate::list::Recorded]| {
        let r = rig.release(lists);
        rig.staging.recycle(r.epoch);
        rig.retire_through(r.epoch);
        // What the submitter says before the next release: all is done.
        let binds_done = rig.last_bind_value();
        if binds_done > 0 {
            assert!(rig.t.wait(&k.dev, binds_done, SECOND).unwrap());
        }
        rig.rel.note_lanes(crate::mem::sparse::hold::Lanes {
            done: [u64::MAX; 2],
            binds_done,
            ..Default::default()
        });
        r
    };
    // In the order of their addresses, so every block gets a few that stay.
    for from in (0..PAGES).step_by(1024) {
        for &i in pinned.iter().filter(|&&i| i / 1024 == from / 1024) {
            rig.engine.pin(at(i));
        }
        let all = Range::new(rig.va(from), 1024 * PAGE);
        release(&[&recorded(&[all], &[])]);
    }
    rig.engine.drop_section(gone);
    release(&[&named]);
    release(&[&named]);
    // (The drop's zero binds go in short drains, one a frame.)
    let mut drains = 0;
    while hold && rig.pool.lock().unwrap().owed_bytes() > 0 && drains < 24 {
        release(&[&named]);
        drains += 1;
    }
    let (start, free) = held(&rig);
    assert!(free > 600 * MB, "{} MB free", free / MB);
    // Bytes that only the card has, in a page it does not own: a write that
    // no list declared. A copy from title memory would lose them.
    let undeclared = live[14];
    rig.pool_put(rig.va(undeclared), &[0xA5; 256]);
    let was: Vec<Backing> = live
        .iter()
        .map(|&i| rig.engine.pages.backing(rig.phys(i as u32)).unwrap())
        .collect();

    // 98 % of the budget.
    *CARD.lock().unwrap() = Some((980, 700 * MB));
    let (mut frames, mut wrote) = (0u32, 0u8);
    let written = live[21];
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while held(&rig).0 > before + 330 * MB && std::time::Instant::now() < deadline {
        // The title writes to a live page all the while.
        wrote = (frames % 200) as u8 + 1;
        rig.bytes
            .patch(rig.phys(written as u32), 0x100, &[wrote; 64]);
        let r = Range::new(rig.va(written) + 0x100, 64);
        rig.engine.record(r, victory_mem::Producer::Hle);
        release(&[&named]);
        frames += 1;
        if frames % 20 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(15));
        }
    }
    let (end, end_free) = held(&rig);
    let moved = (live.iter().zip(&was))
        .filter(|&(&i, b)| rig.engine.pages.backing(rig.phys(i as u32)) != Some(*b))
        .count();
    eprintln!(
        "vk_gpu_pack: {} MB held ({} free) -> {} MB ({} free) in {frames} releases, {moved} of {} \
         live pages moved",
        start / MB,
        free / MB,
        end / MB,
        end_free / MB,
        live.len()
    );
    assert!(end <= before + 330 * MB, "{} MB held", end / MB);
    assert!(moved > 200, "{moved} moved");
    *CARD.lock().unwrap() = Some((800, 0));
    for _ in 0..if hold { 12 } else { 4 } {
        release(&[&named]);
    }
    assert!(!rig.engine.pages.parked_any(), "every move is over");
    for &i in &live {
        let mut want = pattern((i % 250) as u8, PAGE as usize);
        if i == undeclared {
            want[..256].fill(0xA5);
        } else if i == written {
            want[0x100..0x140].fill(wrote);
        }
        let got = rig.pool_read(rig.va(i), PAGE);
        same(&got, &want, &format!("live page {i}"));
    }
    // The tests share the pool: nothing of this one stays in it.
    for &i in &pinned {
        rig.engine.unpin(at(i));
    }
    rig.engine.drop_section(rig.section());
    // (Held binds go once they are old, a short drain a frame.)
    for n in 0..64 {
        if n >= 2 && (!hold || rig.pool.lock().unwrap().owed_bytes() == 0) {
            break;
        }
        release(&[]);
    }
    let mut pool = rig.pool.lock().unwrap();
    assert_eq!(pool.owed_bytes(), 0, "every held bind has landed");
    pool.set_hold(false);
    pool.reclaim_and_take_with_cushion(&[], 0)
        .free(&k.dev.device);
    drop(pool);
    assert!(held(&rig).0 <= before, "{} MB left", held(&rig).0 / MB);
    rig.finish();
}

/// The release's own path on the card: a cutscene's cold pages leave the
/// pool in whole blocks, a page still in use keeps its bytes, and one that
/// comes back has its bytes again.
#[test]
fn vk_gpu_shrink_gives_cold_blocks_back_to_the_driver() {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            *CARD.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
    }
    let Some(k) = Kit::for_test() else { return };
    // 384 MiB, 96 blocks.
    const PAGES: u64 = 6144;
    let rig = Rig::new(k, 31, RING, false);
    let _reset = Reset;
    let held = |rig: &Rig| rig.pool.lock().unwrap().bytes();
    let before = held(&rig).0;
    // The odd ones, but for the city's, are a section of the cutscene's.
    let scene = SectionId(9031);
    let city_page = |i: u64| i % 97 == 0;
    for i in 0..PAGES {
        if i % 2 == 0 || city_page(i) {
            rig.page_at(i, i as u32, (i % 250) as u8);
        } else {
            let p = PhysPage {
                section: scene,
                page: i as u32,
            };
            rig.bytes.put(p, pattern(1, PAGE as usize));
            rig.engine.map(rig.va(i), p);
        }
    }
    // One page in 97 is the city's, named in every release.
    let city: Vec<Range> = (0..PAGES)
        .step_by(97)
        .map(|i| Range::new(rig.va(i), 0x40))
        .collect();
    let city = recorded(&city, &[]);
    let release = |lists: &[&crate::list::Recorded]| {
        let r = rig.release(lists);
        rig.staging.recycle(r.epoch);
        rig.retire_through(r.epoch);
        r
    };
    for at in (0..PAGES).step_by(1024) {
        let all = Range::new(rig.va(at), 1024 * PAGE);
        release(&[&city, &recorded(&[all], &[])]);
    }
    let peak = held(&rig).0;
    assert!(peak - before >= (PAGES - 64) * PAGE - 16 * MB);
    // The title frees it: free backings all over the blocks, over the
    // reserve, so the reclaim itself never runs.
    rig.engine.drop_section(scene);
    release(&[&city]);
    release(&[&city]);
    let (start, free) = held(&rig);
    assert!(free > 128 * MB, "{} MB free", free / MB);
    let usage = crate::mem::usage(&k.dev).device_usage;

    // With room on the card nothing goes, however cold.
    *CARD.lock().unwrap() = Some((800, 0));
    for _ in 0..60 {
        release(&[&city]);
    }
    assert_eq!(held(&rig).0, start);
    // 3 % over the budget.
    *CARD.lock().unwrap() = Some((1030, 512 * MB));
    let mut frames = 0;
    while frames < 1500 && held(&rig).0 > before + 160 * MB {
        release(&[&city]);
        frames += 1;
        if frames % 20 == 0 {
            // Scans are a quarter of a second apart.
            std::thread::sleep(std::time::Duration::from_millis(60));
        }
    }
    let (end, end_free) = held(&rig);
    let back = usage.saturating_sub(crate::mem::usage(&k.dev).device_usage);
    eprintln!(
        "vk_gpu_shrink: {} MB held ({} free) -> {} MB ({} free) in {frames} releases, {} MB back \
         to the driver; {}",
        start / MB,
        free / MB,
        end / MB,
        end_free / MB,
        back / MB,
        take_report()
    );
    // What is left is the free list's cushion (the test card has room).
    assert!(end <= before + 160 * MB && start - end >= 200 * MB);
    assert!(back + 16 * MB >= start - end, "the driver has them");
    for i in [0, 97, 97 * 40] {
        let want = pattern((i % 250) as u8, PAGE as usize);
        same(&rig.pool_read(rig.va(i), PAGE), &want, "a page in use");
    }
    // A page the pool gave up comes back.
    let gone = (0..PAGES)
        .step_by(2)
        .find(|&i| rig.engine.pages.backing(rig.phys(i as u32)).is_none())
        .expect("a page was given up");
    release(&[&recorded(&[Range::new(rig.va(gone), 0x40)], &[])]);
    let want = pattern((gone % 250) as u8, PAGE as usize);
    same(
        &rig.pool_read(rig.va(gone), PAGE),
        &want,
        "a page that came back",
    );
    rig.finish();
}

/// What a scan of 45,000 backed pages (2.8 GB) takes of a processor when none
/// of them is cold, in one hold and in the pieces of `vk-reclaim-scan` (less
/// their pauses): what `scan::rest_ms` saves each time. Prints; asserts nothing
/// about time.
#[test]
#[ignore]
fn vk_cpu_p99_bench_reclaim_scan() {
    const A: u64 = 1 << 34;
    const PAGES: u64 = 45_000;
    let window = Range::new(A, 1 << 33);
    let e = Engine::new(window);
    e.edit_ranges(|t| {
        t.insert(
            window,
            Home {
                class: Class::Section,
                kind: Kind::CardOnly,
                arena: ArenaId(1),
                offset: 0,
            },
        )
        .unwrap()
    });
    for n in 0..PAGES {
        let page = PhysPage {
            section: SectionId(7),
            page: n as u32,
        };
        e.map(A + n * PAGE, page);
    }
    let plan = e.begin_submission(1, &[Range::new(A, PAGES * PAGE)]);
    let backed: Vec<_> = (plan.back.iter().zip(0u32..))
        .map(|(&p, i)| {
            let (block, page) = (i / 64, i % 64);
            (p, Backing { block, page })
        })
        .collect();
    assert_eq!(backed.len() as u64, PAGES);
    e.backed_many(&backed);
    e.take_binds();
    // The time this thread ran, ns (0: not known here).
    let ran = || -> u64 {
        std::fs::read_to_string("/proc/thread-self/schedstat")
            .ok()
            .and_then(|s| s.split(' ').next()?.parse().ok())
            .unwrap_or(0)
    };
    let rule = rule(920, 512 * MB, 200 * MB, 30, true).unwrap();
    for walk in [victory_mem::Walk::Whole, victory_mem::Walk::Pieces] {
        let mut us = [Vec::new(), Vec::new()];
        for _ in 0..40 {
            let t = ran();
            assert!(e.cold_for_reclaim_walk(300, 600, 2048, walk).is_empty());
            let half = ran();
            assert!(e.shrink_scan(300, rule, walk).0.is_empty());
            us[0].push((half - t) / 1000);
            us[1].push((ran() - half) / 1000);
        }
        us.iter_mut().for_each(|v| v.sort_unstable());
        eprintln!(
            "{walk:?}: a cold scan {} us, a shrink scan {} us of a processor",
            us[0][20], us[1][20]
        );
    }
}
