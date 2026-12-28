//! A whole release as the submitting thread sees the engine, in the shape of a
//! dense drive (`city-dense-drive`): what each step of `mem_before` that is this
//! crate's costs. `#[ignore]`d; in a release test build:
//! `release_bench_ --ignored --nocapture --test-threads=1`.

use std::ptr::NonNull;
use std::time::Instant;

use super::*;
use crate::guard::UNIT;
use crate::guard::arm_walk::Walks;
use crate::{Backing, SectionId};

const BASE: u64 = 1 << 34;
/// Pages in the table, all backed; every other one has a second address.
const PAGES: u32 = 100_000;
/// Pages with hot units, spread over the table.
const HOT: u32 = 700;
/// Releases of a frame.
const A_FRAME: u32 = 9;

fn pg(n: u32) -> PhysPage {
    PhysPage {
        section: SectionId(1),
        page: n,
    }
}

struct NoOs;
impl Protector for NoOs {
    fn protect(&self, _: &[GuardOp]) {}
}

/// The hot pages' own bytes; every other page shows the first of them.
struct Bytes(usize);
impl PageBytes for Bytes {
    fn with(&self, pages: &[PhysPage], f: &mut dyn FnMut(&[Option<NonNull<u8>>])) {
        let at = |p: &PhysPage| {
            let k = hot_at(p.page).unwrap_or(0) as usize;
            NonNull::new((self.0 + k * PAGE as usize) as *mut u8)
        };
        f(&pages.iter().map(at).collect::<Vec<_>>());
    }
}

const STRIDE: u32 = PAGES / HOT;
fn hot_page(k: u32) -> u32 {
    k * STRIDE
}
fn hot_at(page: u32) -> Option<u32> {
    (page % STRIDE == 0 && page / STRIDE < HOT).then_some(page / STRIDE)
}

pub(super) struct Rng(pub u64);
impl Rng {
    pub(super) fn next(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

thread_local! {
    /// The hot runs are hashed by four other threads.
    static ELSEWHERE: Cell<bool> = const { Cell::new(false) };
}

struct World {
    e: std::sync::Arc<Engine>,
    mem: Vec<u8>,
    rng: Rng,
    frame: u32,
    n: u32,
    epoch: u64,
}

const STEPS: [&str; 16] = [
    "hash",
    "name",
    "hot",
    "drain",
    "plan",
    "take",
    "park",
    "begin",
    "backed",
    "arm",
    "unkept",
    "judge",
    "binds",
    "pages",
    "claim",
    "mem_before",
];

impl World {
    fn new(walks: Option<Walks>) -> World {
        let e = Engine::new(Range::new(BASE, u64::from(2 * PAGES) * PAGE));
        if let Some(w) = walks {
            e.guards.force_walks(w);
        }
        e.set_protector(Box::new(NoOs));
        // As a run has them.
        e.guards.set_card_rest_us(3000);
        e.guards.force_keep_open(true);
        let mem = vec![1u8; HOT as usize * PAGE as usize];
        e.set_page_bytes(Box::new(Bytes(mem.as_ptr() as usize)));
        let mut maps = Vec::new();
        for p in 0..PAGES {
            maps.push((BASE + u64::from(p) * PAGE, pg(p)));
            if p % 2 == 0 {
                maps.push((BASE + u64::from(PAGES + p) * PAGE, pg(p)));
            }
        }
        e.map_many(&maps);
        for k in 0..64u64 {
            let at = BASE + (k * 1543 % u64::from(PAGES)) * PAGE;
            e.textures
                .watch(TextureId(k as u32 + 1), Range::new(at, 3 * PAGE));
        }
        let mut w = World {
            e: std::sync::Arc::new(e),
            mem,
            rng: Rng(0x9e37_79b9_7f4a_7c15),
            frame: 1,
            n: 0,
            epoch: 0,
        };
        let all = Range::new(BASE, u64::from(PAGES) * PAGE);
        w.release(&[all], &[], &mut [0.0; 16]);
        // The hot units: stored to in every frame until they are hot.
        for _ in 0..40 {
            for k in 0..HOT {
                let units = Self::hot_units(k);
                for u in 0..16u32 {
                    let armed = w.e.guards.armed_mask(pg(hot_page(k)));
                    if units & armed & 1 << u != 0 {
                        w.e.on_touch(pg(hot_page(k)), u * UNIT, true);
                    }
                }
            }
            w.n = 0;
            w.frame += 1;
            w.release(&[], &[], &mut [0.0; 16]);
        }
        w
    }

    /// Some 2,300 units in 1,100 runs on the 700 pages.
    fn hot_units(k: u32) -> u16 {
        [0b0111, 0b0110_0011, 0b1_1000_0100, 0b1111 << (k % 11)][k as usize % 4]
    }

    /// The title's stores before a release: fresh units, and a few of the hot.
    fn stores(&mut self) {
        for _ in 0..300 {
            let p = pg(1
                + STRIDE * self.rng.next(u64::from(HOT)) as u32
                + self.rng.next(u64::from(STRIDE) - 1) as u32);
            let u = self.rng.next(16) as u32;
            self.e.on_touch(p, u * UNIT, true);
        }
        // And its maps of other pages.
        for _ in 0..20 {
            let p = 1 + STRIDE * self.rng.next(u64::from(HOT)) as u32;
            let at = u64::from(PAGES) + self.rng.next(u64::from(PAGES) / 2) * 2 + 1;
            self.e.map(BASE + at * PAGE, pg(p));
        }
        for _ in 0..12 {
            let k = self.rng.next(u64::from(HOT)) as u32;
            let u = Self::hot_units(k).trailing_zeros();
            let at = k as usize * PAGE as usize + (u * UNIT) as usize;
            self.mem[at] = self.mem[at].wrapping_add(1);
        }
    }

    fn names(&mut self) -> (Vec<Range>, Vec<Range>) {
        let end = BASE + u64::from(PAGES) * PAGE;
        let mut named = Vec::new();
        for _ in 0..8 {
            for _ in 0..120 {
                let at = self.rng.next(4096) * 0x9100;
                named.push(Range::new(BASE + at, 256 + self.rng.next(256 << 10)));
            }
            for _ in 0..12 {
                let at = BASE + self.rng.next(64) * PAGE;
                named.push(Range::new(at, end - at));
            }
        }
        // The card writes the same places every time: 1,270 pages, off the
        // hot ones.
        let writes = (0..127u64)
            .map(|k| Range::new(BASE + (k * u64::from(STRIDE) + 7) * PAGE, 10 * PAGE))
            .collect();
        (named, writes)
    }

    /// [`release`](Self::release) while three threads fault on pages of their
    /// own, all through it. What each fault took in the guard table (us).
    fn release_beside_faults(
        &mut self,
        named: &[Range],
        writes: &[Range],
        out: &mut [f64; 16],
    ) -> Vec<f64> {
        let over = std::sync::atomic::AtomicBool::new(false);
        let e = self.e.clone();
        let from = self.rng.next(1 << 20) as u32;
        std::thread::scope(|s| {
            let title: Vec<_> = (0..3u32)
                .map(|t| {
                    let (over, e) = (&over, &e);
                    s.spawn(move || {
                        let (mut us, mut n) = (Vec::new(), from.wrapping_mul(7919) + t);
                        while !over.load(Ordering::Relaxed) {
                            n = n.wrapping_add(3);
                            let p = pg(n % (PAGES / STRIDE) * STRIDE + 2 + t);
                            let t0 = Instant::now();
                            std::hint::black_box(e.guards.on_touch(p, n % 16 * UNIT, true));
                            us.push(t0.elapsed().as_secs_f64() * 1e6);
                            let t0 = Instant::now();
                            while t0.elapsed().as_micros() < 15 {
                                std::hint::spin_loop();
                            }
                        }
                        us
                    })
                })
                .collect();
            self.release(named, writes, out);
            over.store(true, Ordering::Relaxed);
            title.into_iter().flat_map(|t| t.join().unwrap()).collect()
        })
    }

    fn release(&mut self, named: &[Range], writes: &[Range], out: &mut [f64; 16]) {
        let engine = self.e.clone();
        let e = &*engine;
        let mut i = 0;
        let mut step = |out: &mut [f64; 16], t: &mut Instant| {
            out[i] = t.elapsed().as_secs_f64() * 1e6;
            i += 1;
            *t = Instant::now();
        };
        let mut t = Instant::now();
        let hot = locked(&e.carry).hot.clone();
        let early = (!hot.is_empty()).then(|| {
            if !ELSEWHERE.get() {
                return e.hash_hot_early(hot, None);
            }
            // As a run has it: on other processors than the release's.
            std::thread::scope(|s| {
                let par = |items: usize, f: &(dyn Fn(usize, usize) + Sync)| {
                    let shares = items.clamp(1, 24);
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    std::thread::scope(|s| {
                        for _ in 0..4 {
                            s.spawn(|| {
                                loop {
                                    let k = next.fetch_add(1, Ordering::Relaxed);
                                    if k >= shares {
                                        break;
                                    }
                                    f(k, shares);
                                }
                            });
                        }
                    });
                };
                s.spawn(move || e.hash_hot_early(hot, Some(&par)))
                    .join()
                    .unwrap()
            })
        });
        step(out, &mut t);
        e.set_hot_early(early);
        let t0 = Instant::now();
        let mut plan = e.begin_submission_opts(self.frame, named, false, None);
        let begin = t0.elapsed().as_secs_f64() * 1e6;
        for (k, ns) in BEGIN_SUB_LAST.get().into_iter().enumerate() {
            out[1 + k] = ns as f64 / 1e3;
        }
        out[7] = begin;
        i = 8;
        let mut step = |out: &mut [f64; 16], t: &mut Instant| {
            out[i] = t.elapsed().as_secs_f64() * 1e6;
            i += 1;
            *t = Instant::now();
        };
        let mut t = Instant::now();
        let backed: Vec<_> = (plan.back.iter())
            .map(|&p| {
                let b = Backing {
                    block: 1 + p.page / 1024,
                    page: p.page % 1024,
                };
                (p, b)
            })
            .collect();
        e.backed_many(&backed);
        step(out, &mut t);
        let ops = (e.arm_split(&plan, true)).or_else(|| e.arm_split_fresh(&plan, true));
        step(out, &mut t);
        e.take_unkept(&mut plan);
        step(out, &mut t);
        e.arm_protect(&ops.expect("a protector"));
        let pre: Vec<_> = (plan.push.runs.iter())
            .map(|r| {
                let k = hot_at(r.page.page).unwrap_or(0) as usize;
                let at = k * PAGE as usize + r.offset as usize;
                let b = &self.mem[at..at + r.len as usize];
                Some(crate::guard::GuardTable::hash_run(*r, b))
            })
            .collect();
        let mut judged = Vec::new();
        t = Instant::now();
        e.guards.judge_prehashed_opt(&pre, &mut judged);
        step(out, &mut t);
        let (_, claims) = e.take_binds_resolving(writes);
        step(out, &mut t);
        let pages = claim_pages(&claims);
        step(out, &mut t);
        self.epoch += 1;
        e.end_submission_claim(&claims, Some(&pages), GpuEpoch([self.epoch, 0, 0]), &[]);
        step(out, &mut t);
        out[15] = out[7..13].iter().sum();
        self.n += 1;
        if self.n % A_FRAME == 0 {
            self.frame += 1;
        }
    }
}

/// The steps in us, their median and p95, after other work had the caches and
/// straight after one another. `release_bench_steps`.
#[test]
#[ignore]
fn release_bench_steps() {
    hot_prejudge::AS_SHIPPED.set(true);
    let mut w = World::new(None);
    let _ = take_hot_prejudge_report();
    println!(
        "carry: {} runs, {} units",
        locked(&w.e.carry).hot.len(),
        w.e.guards.counters().hot_units
    );
    let mut other = vec![0u8; 48 << 20];
    for cold in [true, false] {
        let mut all: Vec<Vec<f64>> = vec![Vec::new(); STEPS.len()];
        for round in 0..400 {
            w.stores();
            let (named, writes) = w.names();
            if cold {
                for b in other.iter_mut().step_by(64) {
                    *b = b.wrapping_add(1);
                }
                std::hint::black_box(&other);
            }
            let mut us = [0.0; 16];
            w.release(&named, &writes, &mut us);
            if round >= 50 {
                all.iter_mut().zip(us).for_each(|(v, t)| v.push(t));
            }
        }
        println!(
            "cold={cold}: us, median / p95 ({})",
            take_hot_prejudge_report()
        );
        for (name, mut v) in STEPS.iter().zip(all) {
            v.sort_by(f64::total_cmp);
            println!(
                "  {name:>10} {:8.1} {:8.1}",
                v[v.len() / 2],
                v[v.len() * 95 / 100]
            );
        }
    }
}

/// The arm's table step with each of its walks and without: the same releases
/// to every table, one after another. Median and p95, and the first release of a
/// frame's median (us). `release_bench_arm`. With `CONTENDED` set: all of them
/// against none, while three threads fault, and what their faults took.
#[test]
#[ignore]
fn release_bench_arm() {
    hot_prejudge::AS_SHIPPED.set(true);
    let walks = |once, wide, merge| Walks { once, wide, merge };
    let sides = [
        ("old", walks(false, false, false)),
        ("once", walks(true, false, false)),
        ("wide", walks(false, true, false)),
        ("merge", walks(false, false, true)),
        ("all", walks(true, true, true)),
    ];
    let contended = std::env::var("CONTENDED").is_ok();
    let sides = if contended {
        [sides[0], sides[4], sides[0], sides[4], sides[0]]
    } else {
        sides
    };
    let mut worlds = sides.map(|(_, w)| World::new(Some(w)));
    let mut other = vec![0u8; 48 << 20];
    let colds: &[bool] = if contended { &[true] } else { &[true, false] };
    for &cold in colds {
        let mut faults: [Vec<f64>; 5] = Default::default();
        let mut us: [[Vec<f64>; 2]; 5] = Default::default();
        for round in 0..360u32 {
            // (Another first each time.)
            for k in 0..5 {
                let k = (k + round as usize) % 5;
                let w = &mut worlds[k];
                w.stores();
                let (named, writes) = w.names();
                if cold {
                    for b in other.iter_mut().step_by(64) {
                        *b = b.wrapping_add(1);
                    }
                    std::hint::black_box(&other);
                }
                let first = w.n % A_FRAME == 0;
                let mut out = [0.0; 16];
                if contended {
                    faults[k].extend(w.release_beside_faults(&named, &writes, &mut out));
                } else {
                    w.release(&named, &writes, &mut out);
                }
                if round >= 36 {
                    us[k][usize::from(first)].push(out[9]);
                }
            }
        }
        for (((name, _), [rest, first]), mut f) in sides.iter().zip(us).zip(faults) {
            f.sort_by(f64::total_cmp);
            if let Some(n) = f.len().checked_sub(1) {
                println!(
                    "  {name}: a fault's time in the table: mean {:.2}, p99 {:.1}, max {:.0}",
                    f.iter().sum::<f64>() / f.len() as f64,
                    f[n * 99 / 100],
                    f[n]
                );
            }
            let at = |mut v: Vec<f64>, p: usize| {
                v.sort_by(f64::total_cmp);
                v[v.len() * p / 100]
            };
            println!(
                "cold={cold} {name:>6}: arm {:6.1} (p10 {:6.1}, p95 {:6.1}), first of a frame {:6.1} (p10 {:6.1})",
                at(rest.clone(), 50),
                at(rest.clone(), 10),
                at(rest, 95),
                at(first.clone(), 50),
                at(first, 10),
            );
        }
    }
}

/// `begin.hot` and the claim (us), the hot runs hashed here and by other threads.
/// To compare, run it with `VICTORY_MEM_CLAIM_MERGE=0` too. `release_bench_hot`.
#[test]
#[ignore]
fn release_bench_hot() {
    hot_prejudge::AS_SHIPPED.set(true);
    let mut w = World::new(None);
    let mut other = vec![0u8; 48 << 20];
    for (cold, elsewhere) in [(true, false), (true, true), (false, true)] {
        ELSEWHERE.set(elsewhere);
        let _ = take_hot_prejudge_report();
        let mut us: [Vec<f64>; 2] = Default::default();
        for _ in 0..400 {
            w.stores();
            let (named, writes) = w.names();
            if cold {
                for b in other.iter_mut().step_by(64) {
                    *b = b.wrapping_add(1);
                }
                std::hint::black_box(&other);
            }
            let mut out = [0.0; 16];
            w.release(&named, &writes, &mut out);
            us[0].push(out[2]);
            us[1].push(out[14]);
        }
        let report = take_hot_prejudge_report();
        let part = |name: &str| {
            let at = report.find(name).unwrap() + name.len();
            let ms = report[at..].split(' ').next().unwrap().parse::<f64>();
            ms.unwrap() * 2.5
        };
        us.iter_mut().for_each(|v| v.sort_by(f64::total_cmp));
        println!(
            "cold={cold} elsewhere={elsewhere}: hot {:.1} (p10 {:.1}, p95 {:.1}), of it judge {:.0}, effects {:.0}; claim {:.1} (p10 {:.1}, p95 {:.1})",
            us[0][200],
            us[0][40],
            us[0][380],
            part(" judge_ms="),
            part("fx_ms="),
            us[1][200],
            us[1][40],
            us[1][380],
        );
    }
}
