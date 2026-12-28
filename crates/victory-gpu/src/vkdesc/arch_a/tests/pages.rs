//! Pages of every kind of record through [`page`], as `VICTORY_VK_ARCH_A_AVX2`
//! has them staged and as before.

use super::*;
use crate::object::{HRESULT, Iid, S_OK, slot};
use crate::test_card::{backend, class_a, in_vk_with, vvl_clean};

/// The runtime's calls as the card tests of the parent make them.
#[path = "../../tests/harness.rs"]
#[allow(clippy::duplicate_mod, dead_code, unused_imports)]
mod harness;
use harness::*;

// (A glob each has one.)
use super::super::counters::N;
use victory_vk::desc::heap::{ADDRESSES_AT, STRIDES_BYTES};

const MIB: usize = 1 << 20;

// (What `harness` takes from the parent's other helpers.)
fn srv_look(format: u32, dimension: u32, mapping: u32, fields: [u32; 6]) -> [u32; 10] {
    let mut w = [0u32; 10];
    w[..3].copy_from_slice(&[format, dimension, mapping]);
    w[4..].copy_from_slice(&fields);
    w
}
fn uav_look(format: u32, dimension: u32, fields: [u32; 8]) -> [u32; 10] {
    let mut w = [0u32; 10];
    w[..2].copy_from_slice(&[format, dimension]);
    w[2..].copy_from_slice(&fields);
    w
}

type Record = [u8; 32];

/// A small generator (xorshift).
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// Records by kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    Constant,
    ConstantNull,
    Placed,
    /// A placed typed buffer view: its shape is the CPU's.
    PlacedTyped,
    PlacedEmpty,
    Texture,
    Unordered,
    PlacedTexture,
    PlacedUnordered,
    /// Entries of the view table: typed buffer views, nulls, a structure's null.
    Entry,
    /// Entries whose view is gone.
    Gone,
    Zero,
    Garbage,
}
const KINDS: usize = Of::Garbage as usize + 1;

/// Title memory of `len` bytes where a run's lies: below 1 TiB, or a view of it
/// is not named whole in its record. Never freed.
fn low_memory(len: usize) -> usize {
    use windows_sys::Win32::System::Memory::*;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    let how = MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH;
    let at = (0x20..0x80usize)
        // SAFETY: new memory, or none if something is there.
        .map(|k| unsafe { VirtualAlloc((k << 32) as _, len, how, PAGE_READWRITE) } as usize)
        .find(|&at| at != 0)
        .expect("a free place");
    class_a(at, len);
    at
}

struct Rig {
    views: TitleHeap,
    _cpu: TitleHeap,
    records: [Vec<Record>; KINDS],
    rng: Rng,
}

impl Rig {
    /// A heap of `pages` pages of records, every slot of it the ring's.
    fn new(pages: u32) -> Rig {
        let _ = backend();
        img::ALL_RING.store(true, Relaxed);
        crate::descriptor::ALL_IN_RING.store(true, Relaxed);
        let mem = victory_vk::platform::host_alloc(pages as usize * 4096, false).expect("memory");
        let views = make_heap(0, pages * 128, true, Some(mem.ptr as usize));
        let cpu = make_heap(0, 16, false, None);
        let data = low_memory(16 * MIB) as u64;
        // The textures of placed memory: 64 KiB each.
        let images = data + 8 * MIB as u64;
        let at = cpu.handle(0);
        let made = |n: u64, make: &dyn Fn(u64)| -> Vec<Record> {
            (0..n)
                .map(|i| {
                    make(i);
                    record_at(at)
                })
                .collect()
        };
        let buffer = |format: u32, stride: u32, num: u32, unordered: bool, i: u64| {
            let place = data + i * 1024;
            let (lo, hi) = (place as u32, (place >> 32) as u32);
            let words = if unordered {
                [format, 1, 0, 0, num, stride, 0, 0, 0, 0, lo, hi, 0, 0, 0, 0]
            } else {
                [
                    format, 1, 0x1688, 0, 0, 0, num, stride, 0, 0, lo, hi, 0, 0, 0, 0,
                ]
            };
            let mut r = [0u32; 14];
            (r[0], r[4]) = (1, 1 << 16);
            create_placed(unordered, r, words, at);
        };
        let texture = |unordered: bool, i: u64| {
            let place = images + i * 0x1_0000;
            let mut r = [0u32; 14];
            (r[0], r[4], r[6]) = (3, 64, 64);
            (r[7], r[8], r[9]) = (1 | 1 << 16, 28, 1);
            r[12] = if unordered { 4 } else { 0 };
            let look = if unordered { uav_2d() } else { srv_2d() };
            let mut w = [0u32; 16];
            w[..10].copy_from_slice(&look);
            (w[10], w[11]) = (place as u32, (place >> 32) as u32);
            create_placed(unordered, r, w, at);
        };
        let null: This = std::ptr::null();
        let mut records: [Vec<Record>; KINDS] = Default::default();
        let mut put = |of: Of, r: Vec<Record>| records[of as usize] = r;
        put(
            Of::Constant,
            made(2048, &|i| create_cbv(at, data + i * 256, 256)),
        );
        put(Of::ConstantNull, made(1, &|_| create_cbv(at, 0, 0)));
        put(
            Of::Placed,
            made(2048, &|i| buffer(0, 4 << (i % 3), 16, i % 4 == 0, i)),
        );
        put(
            Of::PlacedTyped,
            made(64, &|i| buffer(28, 0, 64, i % 2 == 0, i)),
        );
        put(
            Of::PlacedEmpty,
            made(4, &|i| buffer(0, 16, 0, i % 2 == 0, i)),
        );
        put(
            Of::Texture,
            made(512, &|_| make_srv(committed_texture(1, 0), srv_2d(), at)),
        );
        put(
            Of::Unordered,
            made(64, &|_| make_uav(committed_texture(1, 4), uav_2d(), at)),
        );
        put(Of::PlacedTexture, made(64, &|i| texture(false, i)));
        put(Of::PlacedUnordered, made(32, &|i| texture(true, 64 + i)));
        let mut entries = made(1, &|_| make_srv(null, srv_2d(), at));
        entries.extend(made(1, &|_| make_uav(null, uav_2d(), at)));
        entries.extend(made(1, &|_| {
            make_srv(null, srv_look(0, 1, 0x1688, [0, 0, 16, 16, 0, 0]), at)
        }));
        entries.extend(made(1, &|_| {
            make_srv(null, srv_look(0, 11, 0x1688, [0; 6]), at)
        }));
        put(Of::Entry, entries);
        let tag = crate::descriptor::VIEW_TAG;
        let words = |w: [u32; 3]| {
            let mut r = [0x5au8; 32];
            for (b, w) in r.chunks_exact_mut(4).zip(w) {
                b.copy_from_slice(&w.to_le_bytes());
            }
            r
        };
        put(
            Of::Gone,
            vec![
                words([tag, 77, 12345]),
                words([tag, u32::MAX, 5]),
                words([tag, 0, 2 << 30 | 3]),
            ],
        );
        put(Of::Zero, vec![[0; 32]]);
        put(
            Of::Garbage,
            (1..64u32)
                .map(|i| words([i * 0x0101_0101, i, !i]))
                .chain([words([u32::MAX; 3])])
                .collect(),
        );
        Rig {
            views,
            _cpu: cpu,
            records,
            rng: Rng(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn any(&mut self, of: Of) -> Record {
        let r = &self.records[of as usize];
        r[self.rng.below(r.len())]
    }

    /// Of `(kind, weight)`, one by its weight.
    fn pick(&mut self, mix: &[(Of, usize)]) -> Record {
        let mut n = self.rng.below(mix.iter().map(|m| m.1).sum());
        for &(of, w) in mix {
            if n < w {
                return self.any(of);
            }
            n -= w;
        }
        unreachable!()
    }

    /// The title writes page `p`, and the sync gets its bytes.
    fn sync(&self, p: u32, page: &[Record; 128]) -> (u64, u64) {
        for (k, r) in page.iter().enumerate() {
            write_raw(self.views.handle(p * 128 + k as u32), *r);
        }
        let mut snap = addr_snapshot();
        sync(self.views.at(), self.views.start, p, page, snap.as_mut())
    }
}

fn sync(
    heap: usize,
    start: u64,
    p: u32,
    page: &[Record; 128],
    snap: Option<&mut std::sync::Arc<victory_vk::addr::AddrTable>>,
) -> (u64, u64) {
    let from = start as usize + p as usize * 4096;
    // SAFETY: the rig's heap, which lives as long as it.
    let heap = unsafe { &*(heap as *const Heap) };
    let first = u64::from(p) * 128;
    let slots = first..first + 128;
    sync_page_fast(heap, page.as_flattened(), from, start, 32, slots, snap)
}

/// `old` pages are staged as with the switch off.
fn old_way(old: bool) {
    OLD_WAY.set(Some(old));
}

/// Two halves of a heap get the same records in the same order, one as before
/// and one by the switch's path: after every batch each slot of the one holds
/// what its fellow does (every binding, the strides entry), is owned and
/// remembered alike, and what a page counted is the same.
#[test]
fn gpu_vk_arch_a_pages_come_out_as_before() {
    if !in_vk_with(&[
        ("VICTORY_VK_GPU_DESC_XLAT", "force"),
        ("VICTORY_VK_GPU_DESC_XLAT_VERIFY", "1"),
    ]) {
        return;
    }
    const PAGES: u32 = 24;
    let mut rig = Rig::new(PAGES * 2);
    let b = backend();
    let all = [
        Of::Constant,
        Of::ConstantNull,
        Of::Placed,
        Of::PlacedTyped,
        Of::PlacedEmpty,
        Of::Texture,
        Of::Unordered,
        Of::PlacedTexture,
        Of::PlacedUnordered,
        Of::Entry,
        Of::Gone,
        Of::Zero,
        Of::Garbage,
    ];
    // The first rounds go through every record there is, page by page: whoever
    // meets an entry first puts it on the card, or finds that it cannot be yet,
    // so its slot is the card's in one half and still the CPU's in the other.
    // (What they hold is the same.) Then all have settled.
    const SETTLE: usize = 24;
    let every: Vec<Record> = rig.records.concat();
    let mut pages = vec![[[0u8; 32]; 128]; PAGES as usize];
    let x = b.heap.gpu_desc().unwrap().core.x.as_ref().unwrap();
    let mut seen = [0u64; N];
    for round in 0..SETTLE + 48 {
        crate::frame::pass_for_test(1);
        if round < SETTLE {
            let pass = every.iter().cycle().skip(round / 6 * PAGES as usize * 128);
            for (to, r) in pages.as_flattened_mut().iter_mut().zip(pass) {
                *to = if round % 6 == 0 { *r } else { *to };
            }
        }
        for p in 0..PAGES {
            // A page of one kind, of all, or mostly of the card's; a third of
            // the slots keep the record they had, and some pages all.
            let one = [(all[(p as usize + round) % all.len()], 1)];
            let mixed = all.map(|k| (k, 1));
            let usual = [
                (Of::Constant, 40),
                (Of::Placed, 30),
                (Of::Texture, 20),
                (Of::PlacedTexture, 8),
                (Of::PlacedTyped, 1),
                (Of::Garbage, 1),
            ];
            let mix: &[(Of, usize)] = match rig.rng.below(4) {
                0 => &one,
                1 => &mixed,
                2 => &usual,
                _ => &[],
            };
            if !mix.is_empty() && round >= SETTLE {
                for k in 0..128 {
                    if rig.rng.below(3) != 0 {
                        pages[p as usize][k] = rig.pick(mix);
                    }
                }
            }
            // (Which half goes first changes: the first to meet an entry puts
            // it on the card.)
            let before = [false, true].map(|second| {
                let old = (round + p as usize).is_multiple_of(2) ^ second;
                old_way(old);
                let was = COUNTS_HERE.with(|c| std::array::from_fn::<u64, N, _>(|i| c[i].get()));
                let n = rig.sync(p + if old { 0 } else { PAGES }, &pages[p as usize]);
                old_way(false);
                let now = COUNTS_HERE.with(|c| std::array::from_fn::<u64, N, _>(|i| c[i].get()));
                (n, std::array::from_fn::<u64, N, _>(|i| now[i] - was[i]))
            });
            for (s, n) in seen.iter_mut().zip(before[0].1) {
                *s += n;
            }
            let cases = |c: [u64; N]| {
                [
                    C_GPU,
                    C_EXC_TEX,
                    C_EXC_STATE,
                    C_EXC_OTHER,
                    C_CLAIMS,
                    C_RELEASES,
                    C_CPU_UNCH,
                    C_CPU_LAZY,
                    C_GPU_TEXEL,
                    C_GPU_IMG,
                    C_IMG_CLAIMS,
                    C_EXC_DICT_IMG,
                    C_EXC_DICT_TEXEL,
                    C_EXC_DICT_CAP,
                ]
                .map(|i| c[i])
            };
            if round >= SETTLE {
                assert_eq!(before[0].0, before[1].0, "round {round} page {p}");
                assert_eq!(
                    cases(before[0].1),
                    cases(before[1].1),
                    "round {round} page {p}"
                );
            }
        }
        run_an_empty_list();
        let t = table(false);
        for k in 0..PAGES * 128 {
            let holds = |s: u32| {
                (
                    b.heap.slot_bytes(s),
                    b.heap.texel_heap_bytes(s),
                    b.heap.image_heap_bytes(s),
                    b.strides.mapped_entry(s),
                )
            };
            let state = |s: u32| {
                let m = &t.slots[s as usize];
                (
                    (x.gpu.get(s), x.tx.get(s), x.img.get(s)),
                    (
                        m.kind.load(Relaxed),
                        m.seen.load(Relaxed),
                        m.tex.load(Relaxed),
                    ),
                )
            };
            let (s, words) = (
                k + PAGES * 128,
                words32(&pages[k as usize / 128][k as usize % 128]),
            );
            assert_eq!(holds(k), holds(s), "round {round}, slot {k}: {words:x?}");
            if round >= SETTLE {
                assert_eq!(state(k), state(s), "round {round}, slot {k}: {words:x?}");
            }
        }
    }
    // Every kind of answer was met.
    for (i, what) in [
        (C_GPU, "the card's"),
        (C_GPU_IMG, "texture views of the card's"),
        (C_EXC_TEX, "placed textures of the CPU's"),
        (C_EXC_OTHER, "shapes of the CPU's"),
        (C_EXC_DICT_CAP, "entries that are gone"),
        (C_CLAIMS, "handed over"),
        (C_IMG_CLAIMS, "handed over from an image"),
        (C_RELEASES, "taken back"),
        (C_CPU_UNCH, "unchanged"),
        (C_CPU_LAZY, "left lazily"),
    ] {
        assert!(seen[i] > 0, "no records {what}");
    }
    g_done(b);
    assert_eq!(COUNTS.sum(C_VERIFY_BAD), 0);
    let checked = COUNTS.sum(C_VERIFY_OK);
    assert!(checked > 1000, "{checked}");
    vvl_clean();
}

fn g_done(b: &Backend) {
    std::thread::sleep(std::time::Duration::from_millis(200));
    verify_check(b, heap_start());
}

/// `--ignored --nocapture`, in the process that `VICTORY_TEST_CHILD` names: what
/// a page of 128 records takes, on one thread and on six, both ways by turns.
/// (us a page: of all pages of a turn together, the least turn and the median.)
#[test]
#[ignore]
fn gpu_vk_arch_a_page_bench() {
    if !in_vk_with(&[("VICTORY_VK_GPU_DESC_XLAT", "force")]) {
        return;
    }
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: this thread's priority.
    let up = || unsafe { SetThreadPriority(GetCurrentThread(), 15) };
    up();
    const PAGES: u32 = 1024;
    let mut rig = Rig::new(PAGES);
    let mixes: [(&str, &[(Of, usize)], usize); 5] = [
        ("constants", &[(Of::Constant, 1)], 0),
        ("buffers", &[(Of::Constant, 6), (Of::Placed, 4)], 0),
        ("textures", &[(Of::Texture, 1)], 0),
        ("placed tex", &[(Of::PlacedTexture, 1)], 0),
        (
            "the run's",
            &[
                (Of::Constant, 45),
                (Of::Placed, 25),
                (Of::Zero, 10),
                (Of::Texture, 14),
                (Of::PlacedTexture, 6),
            ],
            16,
        ),
    ];
    for (name, mix, cpu_every) in mixes {
        for threads in [1usize, 6] {
            let mut us: [Vec<[f64; 3]>; 2] = Default::default();
            // A run's 10,000 pages and more a way.
            for turn in 0..32usize {
                crate::frame::pass_for_test(1);
                let mut pages = vec![[[0u8; 32]; 128]; PAGES as usize];
                for (p, page) in pages.iter_mut().enumerate() {
                    for r in page.iter_mut() {
                        *r = rig.pick(mix);
                    }
                    // Every sixteenth page has records of the CPU's: some new,
                    // some as they were, some no longer ours.
                    if cpu_every != 0 && p % cpu_every == 0 {
                        for k in 0..7 {
                            page[k * 18] = match k {
                                0 | 1 => rig.records[Of::PlacedTyped as usize][k],
                                2 => rig.any(Of::Garbage),
                                _ => rig.any(Of::PlacedTyped),
                            };
                        }
                    }
                }
                let old = turn % 2 == 0;
                let _ = COUNTS.take();
                let (at, start) = (rig.views.at(), rig.views.start);
                let next = std::sync::atomic::AtomicU32::new(0);
                let gate = std::sync::Barrier::new(threads);
                let (t, c0) = (std::time::Instant::now(), tsc());
                let ticks: Vec<u64> = std::thread::scope(|s| {
                    let all: Vec<_> = (0..threads)
                        .map(|_| {
                            s.spawn(|| {
                                up();
                                old_way(old);
                                gate.wait();
                                // (A table for all of a thread's pages.)
                                let mut snap = addr_snapshot();
                                let mut ticks = 0;
                                loop {
                                    let p = next.fetch_add(1, Relaxed);
                                    let Some(page) = pages.get(p as usize) else {
                                        break;
                                    };
                                    // (As the sync has it: read just now.)
                                    let page = std::hint::black_box(*page);
                                    let t = tsc();
                                    sync(at, start, p, &page, snap.as_mut());
                                    ticks += tsc() - t;
                                }
                                ticks
                            })
                        })
                        .collect();
                    all.into_iter().map(|t| t.join().unwrap()).collect()
                });
                let ns = t.elapsed().as_nanos() as f64 / (tsc() - c0) as f64;
                let c = COUNTS.take();
                if turn >= 4 {
                    let us_of = |ns: u64| ns as f64 / 1e3 / f64::from(PAGES);
                    let whole = us_of(ticks.iter().sum()) * ns;
                    us[usize::from(!old)].push([whole, us_of(c[C_CPU_NS]), us_of(c[C_COPY_NS])]);
                }
                // (A ring's slots come round many batches later.)
                run_an_empty_list();
                run_an_empty_list();
            }
            let mut line = format!("bench {name:<10} {threads} threads, us a page (cpu, copy):");
            for (v, way) in us.iter_mut().zip(["before", "now"]) {
                v.sort_by(|a, b| a[0].total_cmp(&b[0]));
                let (l, m) = (v[0], v[v.len() / 2]);
                line += &format!(
                    "  {way} {:.2} ({:.2}, {:.2}) median {:.2}",
                    l[0], l[1], l[2], m[0]
                );
            }
            eprintln!("{line}");
        }
    }
    vvl_clean();
}
