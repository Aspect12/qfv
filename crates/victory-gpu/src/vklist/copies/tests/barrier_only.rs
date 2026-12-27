//! Lists that hold barriers and nothing else (`VICTORY_VK_BARRIER_LIST_FAST`):
//! what one costs from `Reset` to `Close`.

use super::super::super::lifecycle::FAST;
use super::*;
use windows::Win32::Graphics::Direct3D12::*;

/// Pages of the pool that the textures share: each lies on the pages of the one
/// [`SHARED`] before it, as the title's transient targets do.
const SHARED: usize = 40;

/// Textures of the title on the alias pool, two on each place, and as many off it.
struct Scene {
    pooled: Vec<This>,
    own: Vec<This>,
    buffer: This,
    allocator: This,
}

static PLACES: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// The kernel side's answer: the pages of a texture of [`PLACES`].
fn pages_of(address: usize, len: usize, out: &mut Vec<(usize, usize)>) {
    let mut places = PLACES.lock().unwrap();
    let i = places
        .iter()
        .position(|&(a, _)| a == address)
        .unwrap_or_else(|| {
            places.push((address, len));
            places.len() - 1
        });
    let first = i % SHARED * 64;
    out.extend((0..len.div_ceil(64 << 10)).map(|p| (1, first + p)));
}

fn target(size: u32, mips: u32) -> This {
    let t = texture(Tex {
        format: 28,
        width: size,
        height: size,
        layers: 1,
        mips,
        samples: 1,
        flags: 1 | 4,
    });
    texture_of(t).expect("its vk texture");
    t
}

fn scene() -> Scene {
    newest_device();
    crate::set_physical_pages_of(pages_of);
    let pooled: Vec<This> = (0..SHARED * 2).map(|_| target(256, 1)).collect();
    let own: Vec<This> = (0..SHARED * 2).map(|_| target(256, 2)).collect();
    let on_pool = |t: &This| {
        crate::vk_tex::global()
            .aliased_target(*t as usize)
            .is_some()
    };
    assert!(pooled.iter().all(on_pool) && !own.iter().any(on_pool));
    Scene {
        pooled,
        own,
        buffer: buffer_at(title() + 0xd_0000, 0x1000),
        allocator: allocator(),
    }
}

impl Scene {
    fn end(self) {
        for o in self.pooled.into_iter().chain(self.own) {
            assert_eq!(release(o), 0);
        }
        assert_eq!(release(self.buffer), 0);
        assert_eq!(release(self.allocator), 0);
    }
}

/// The title's newer layout, which has the enhanced barriers.
fn newest_device() {
    let level11 = crate::object::guid(
        0x5405c344,
        0xd457,
        0x444e,
        [0xb4, 0xdd, 0x23, 0x66, 0xe4, 0x5a, 0xee, 0x39],
    );
    let mut d: This = std::ptr::null();
    assert_eq!(
        crate::device::create(
            std::ptr::null(),
            &crate::device::CHECKED_VERSION,
            &level11,
            &mut d
        ),
        S_OK
    );
}

fn reset(l: This, a: This) {
    let f = slot::<extern "system" fn(This, This, This) -> HRESULT>(l, 0x50);
    assert_eq!(f(l, a, std::ptr::null()), S_OK);
}

const PIXEL_READ: u32 = 0x80;
const UNORDERED: u32 = 0x8;

/// `n` barriers of the kinds the title mixes: mostly transitions, a UAV barrier
/// and an aliasing one among each eight.
fn legacy_mix(s: &Scene, seed: usize, n: usize) -> Vec<B> {
    (0..n)
        .map(|i| {
            let at = seed + i;
            let t = [&s.pooled, &s.own][at % 2][seed % 2 * SHARED + at / 2 % SHARED];
            let kind = |kind, first: This, second| B {
                kind,
                flags: 0,
                first,
                second,
                last: 0,
            };
            match i % 8 {
                3 => kind(2, t, 0),
                5 => kind(2, s.buffer, 0),
                7 => kind(1, std::ptr::null(), t as u64),
                2 | 6 => transition(t, PIXEL_READ, RENDER_TARGET),
                4 => transition(t, UNORDERED, PIXEL_READ),
                _ => transition(t, RENDER_TARGET, PIXEL_READ),
            }
        })
        .collect()
}

/// The same as enhanced texture barriers.
fn enhanced_mix(s: &Scene, seed: usize, n: usize) -> Vec<D3D12_TEXTURE_BARRIER> {
    let (rt, read) = (
        (
            D3D12_BARRIER_SYNC_RENDER_TARGET,
            D3D12_BARRIER_ACCESS_RENDER_TARGET,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        ),
        (
            D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        ),
    );
    let uav = (
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
    );
    let none = (
        D3D12_BARRIER_SYNC_NONE,
        D3D12_BARRIER_ACCESS_NO_ACCESS,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
    );
    (0..n)
        .map(|i| {
            let at = seed + i;
            let t = [&s.pooled, &s.own][at % 2][seed % 2 * SHARED + at / 2 % SHARED];
            let (b, a) = match i % 8 {
                3 => (uav, uav),
                7 => (none, rt),
                2 | 6 => (read, rt),
                4 => (uav, read),
                _ => (rt, read),
            };
            let mut out = D3D12_TEXTURE_BARRIER {
                SyncBefore: b.0,
                SyncAfter: a.0,
                AccessBefore: b.1,
                AccessAfter: a.1,
                LayoutBefore: b.2,
                LayoutAfter: a.2,
                ..Default::default()
            };
            out.Subresources.IndexOrFirstMipLevel = u32::MAX;
            // SAFETY: the field is a borrowed interface pointer, and only its
            // address is read.
            out.pResource = unsafe { std::mem::transmute_copy(&t) };
            out
        })
        .collect()
}

fn enhanced(l: This, list: &[D3D12_TEXTURE_BARRIER]) {
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: list.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pTextureBarriers: list.as_ptr(),
        },
    };
    slot::<extern "system" fn(This, u32, *const D3D12_BARRIER_GROUP)>(l, 0x490)(l, 1, &group);
}

fn ticks() -> u64 {
    // SAFETY: every x86-64 processor has it.
    unsafe { std::arch::x86_64::_rdtsc() }
}

/// The ns of a tick.
fn tick_ns() -> f64 {
    let (t, c) = (Instant::now(), ticks());
    std::thread::sleep(Duration::from_millis(100));
    t.elapsed().as_nanos() as f64 / (ticks() - c) as f64
}

/// Prints what `Reset`, one barrier call and `Close` cost (the lower quartile), with the caches as the
/// last list left them and after other work took them; asserts nothing about time.
#[test]
fn gpu_vk_barrier_list_bench() {
    if !in_vk() {
        return;
    }
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: the pseudo handle of the calling thread. (Below this priority each
    // lock is two system calls.)
    unsafe { SetThreadPriority(GetCurrentThread(), victory_mem::ceiling::FLOOR) };
    const LISTS: usize = 32;
    const ROUNDS: usize = 40;
    backend();
    let s = scene();
    let ns = tick_ns();
    let lists: Vec<This> = (0..LISTS).map(|_| new_list(s.allocator)).collect();
    lists.iter().for_each(|&l| close(l));
    // Arenas in reserve, as a run has: else each reset waits for its own.
    let more: Vec<This> = (0..LISTS * 2).map(|_| new_list(s.allocator)).collect();
    for l in more {
        close(l);
        assert_eq!(release(l), 0);
    }
    let mut other = vec![1u64; (12 << 20) / 8];
    for newer in [false, true] {
        for n in [1usize, 4, 16, 64] {
            let legacy: Vec<_> = (0..LISTS).map(|i| legacy_mix(&s, i * 5, n)).collect();
            let groups: Vec<_> = (0..LISTS).map(|i| enhanced_mix(&s, i * 5, n)).collect();
            for cold in [false, true] {
                // By turns the old way and the new.
                let mut took: [[Vec<u64>; 4]; 2] = Default::default();
                // (The walk of `other` takes most of a cold round.)
                let rounds = if cold { ROUNDS / 2 } else { ROUNDS * 2 };
                for round in 0..rounds * 2 {
                    let took = &mut took[round % 2];
                    FAST.store((round % 2) as u8, Relaxed);
                    for (i, &l) in lists.iter().enumerate() {
                        if cold {
                            other.iter_mut().step_by(8).for_each(|x| *x += 1);
                        }
                        let t0 = ticks();
                        reset(l, s.allocator);
                        let t1 = ticks();
                        if newer {
                            enhanced(l, &groups[i]);
                        } else {
                            barriers(l, &legacy[i]);
                        }
                        let t2 = ticks();
                        close(l);
                        let t3 = ticks();
                        if round > 3 {
                            for (v, d) in took.iter_mut().zip([t1 - t0, t2 - t1, t3 - t2, t3 - t0])
                            {
                                v.push(d);
                            }
                        }
                    }
                    // The reset thread brings the arenas back.
                    std::thread::sleep(Duration::from_micros(500));
                }
                let ns = took.map(|t| {
                    t.map(|mut v| {
                        v.sort_unstable();
                        v[v.len() / 4] as f64 * ns
                    })
                });
                eprintln!(
                    "{} {n:2} {}: [reset, barriers, close, all] {:5.0?} -> {:5.0?} ns",
                    if newer { "enhanced" } else { "legacy  " },
                    if cold { "cold" } else { "warm" },
                    ns[0],
                    ns[1],
                );
            }
        }
    }
    FAST.store(2, Relaxed);
    for l in lists {
        assert_eq!(release(l), 0);
    }
    s.end();
}

/// The recorder's events that `VICTORY_VK_CHAIN_TRACE` logs.
static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

struct Listener;

impl tracing::Subscriber for Listener {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, e: &tracing::Event<'_>) {
        struct Line(String);
        impl tracing::field::Visit for Line {
            fn record_debug(&mut self, f: &tracing::field::Field, v: &dyn std::fmt::Debug) {
                if f.name() == "message" {
                    self.0 = format!("{v:?}");
                }
            }
        }
        let mut line = Line(String::new());
        e.record(&mut line);
        if line.0.starts_with("vk chain:") {
            SAID.lock().unwrap().push(line.0);
        }
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// What the recorder did since the last time, without what differs from one
/// recording to the next (the command buffer's handle).
fn said() -> Vec<String> {
    victory_vk::list::chain_trace::hit("a call");
    let said = std::mem::take(&mut *SAID.lock().unwrap());
    said.into_iter()
        .filter(|l| !l.contains("---- ") && !l.contains("HIT:"))
        .map(|l| {
            // Before or after the mark, it is the same event.
            let l = l.replace("before: ", "").replace("after: ", "");
            match (l.find("cb="), l.find(" src=")) {
                (Some(a), Some(b)) => format!("{}{}", &l[..a], &l[b..]),
                _ => l,
            }
        })
        .collect()
}

/// What a closed list keeps, in order: the images held (by address), those it
/// used on the pool, and which slots it used.
fn kept(l: This) -> String {
    let side = crate::list::vk_side(l).unwrap();
    let Phase::Closed(e, keep) = &side.phase else {
        panic!("not closed");
    };
    let at = |t: &Arc<TexImage>| Arc::as_ptr(t) as usize;
    let r = e.rec();
    format!(
        "{:x?}",
        (
            keep.held.iter().map(|h| at(&h.snap)).collect::<Vec<_>>(),
            keep.alias.items().map(at).collect::<Vec<_>>(),
            keep.alias.used_bits(),
            keep.backs.is_some(),
            (r.segments.len(), r.clamps.len(), r.hoisted, r.staged.len()),
            (&r.gpu_writes, &r.named, &r.named_exact, &r.named_weak),
        )
    )
}

/// One of the calls of a random list.
enum Call {
    Legacy(Vec<B>),
    Enhanced(Vec<D3D12_TEXTURE_BARRIER>),
    /// Groups with no barriers given: the coarse one.
    Coarse(u32),
    /// `SyncBottomOfPipeX`.
    Sync(u32),
    /// A barrier and a copy: such a list is closed the long way.
    Copy,
}

fn random_calls(s: &Scene, x: &mut u64) -> Vec<Call> {
    let mut next = |n: usize| {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        (*x >> 20) as usize % n
    };
    let states = [
        0, 4, 8, 0x10, 0x20, 0x40, 0x80, 0xc0, 0x400, 0x800, 0x1000, 0x2000,
    ];
    (0..next(5))
        .map(|_| {
            let n = 1 + next(6);
            match next(9) {
                0..4 => {
                    let mut list = legacy_mix(s, next(500), 8);
                    for _ in 0..n {
                        let r = [&s.pooled, &s.own][next(2)][next(SHARED * 2)];
                        let r = if next(8) == 0 { s.buffer } else { r };
                        let mut b = transition(r, states[next(12)], states[next(12)]);
                        // Halves of split barriers, and a type that is none.
                        b.flags = [0, 0, 0, 1, 2][next(5)];
                        if next(20) == 0 {
                            b.kind = 9;
                        }
                        list.push(b);
                    }
                    list.drain(..next(8));
                    Call::Legacy(list)
                }
                4..7 => {
                    let mut list = enhanced_mix(s, next(500), 8 + n);
                    // The other image of the same pages, in the same call.
                    if next(3) == 0 {
                        let t = s.pooled[next(SHARED * 2)];
                        // SAFETY: as in `enhanced_mix`.
                        list[n].pResource = unsafe { std::mem::transmute_copy(&t) };
                    }
                    list.drain(..next(8));
                    Call::Enhanced(list)
                }
                7 if next(2) == 0 => Call::Coarse(1 + next(3) as u32),
                7 => Call::Sync([0x0010_0000, 0x8000_0000, 0][next(3)]),
                _ if next(3) == 0 => Call::Copy,
                _ => Call::Legacy(Vec::new()),
            }
        })
        .collect()
}

/// Random lists of barriers, recorded with the switch off and on: the recorder is
/// asked for the same barriers and discards and emits the same, the closed lists
/// hold and claim the same images, the counts move alike, and both run. (The
/// images' order, uses and holds are the state that the pool's owners get.)
#[test]
fn gpu_vk_barrier_lists_record_the_same_with_the_switch_on_and_off() {
    if !in_vk_with(&[
        ("VICTORY_VK_CHAIN_TRACE", "none"),
        ("VICTORY_VK_VVL_SYNC", "1"),
    ]) {
        return;
    }
    tracing::subscriber::set_global_default(Listener).unwrap();
    backend();
    let s = scene();
    let (src, dst) = (
        buffer_at(title() + 0xe_0000, 0x400),
        buffer_at(title() + 0xe_1000, 0x400),
    );
    let lists: [This; 2] = std::array::from_fn(|_| {
        let l = new_list(s.allocator);
        close(l);
        l
    });
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let (mut events, mut held) = (0, 0);
    for n in 0..300 {
        let calls = random_calls(&s, &mut x);
        let both: [_; 2] =
            std::array::from_fn(|on| {
                FAST.store(on as u8, Relaxed);
                let l = lists[on];
                said();
                let before = counts();
                reset(l, s.allocator);
                let mut events = Vec::new();
                for c in &calls {
                    match c {
                        Call::Legacy(list) => barriers(l, list),
                        Call::Enhanced(list) => enhanced(l, list),
                        Call::Coarse(n) => slot::<extern "system" fn(This, u32, *const u8)>(
                            l, 0x490,
                        )(l, *n, std::ptr::null()),
                        Call::Sync(flags) => {
                            crate::list::vk_side(l).unwrap().console_sync(*flags);
                        }
                        Call::Copy => {
                            barriers(l, &[transition(dst, COPY_DEST, COPY_DEST)]);
                            copy_buffer(l, dst, 0, src, 0, 0x100);
                        }
                    }
                    events.push(said());
                }
                close(l);
                events.push(said());
                let after = counts();
                let moved = [
                    after.barriers - before.barriers,
                    after.coarse_barriers - before.coarse_barriers,
                    after.buffer_barriers - before.buffer_barriers,
                    after.unknown_barriers - before.unknown_barriers,
                    after.buffer_copies - before.buffer_copies,
                ];
                assert_eq!(after.skipped, before.skipped);
                (events, kept(l), moved)
            });
        assert_eq!(both[0].0, both[1].0, "list {n}: the recorder's events");
        assert_eq!(both[0].1, both[1].1, "list {n}: what it keeps");
        assert_eq!(both[0].2, both[1].2, "list {n}: its counts");
        events += both[1].0.iter().map(Vec::len).sum::<usize>();
        held += usize::from(!both[1].1.starts_with("([],"));
        if n % 10 == 0 {
            FAST.store((n / 10 % 2) as u8, Relaxed);
            run(&lists);
        }
    }
    assert!(events > 700 && held > 150, "{events} events, {held} held");
    FAST.store(2, Relaxed);
    for o in lists.into_iter().chain([src, dst]) {
        assert_eq!(release(o), 0);
    }
    s.end();
    vvl_clean();
}

/// A list of barriers between lists that draw and set roots: what those set is
/// gone at the next reset, whichever kind of list came between.
#[test]
fn gpu_vk_a_reset_after_barriers_leaves_nothing_set() {
    if !in_vk() {
        return;
    }
    backend();
    let s = scene();
    let l = new_list(s.allocator);
    close(l);
    for n in 0..24u32 {
        FAST.store(u8::from(n % 5 != 4), Relaxed);
        reset(l, s.allocator);
        {
            let mut side = crate::list::vk_side(l).unwrap();
            let new = crate::vklist::BindMemo::default();
            assert!(side.memo.iter().all(|m| *m == new), "list {n}");
            assert!(side.vertex.iter().all(|v| v.address == 0 && v.size == 0));
            assert!(side.roots.iter().all(Vec::is_empty));
            if n & 1 != 0 {
                side.set_view(n & 2 != 0, 3, 0x1000 * u64::from(n));
            }
            if n & 4 != 0 {
                side.vertex[2].address = 0x1000;
                side.vb_gen += 1;
            }
            if n & 8 != 0 {
                // As a bind that finished a stage.
                side.memo[1].base = Some((1, 1));
                side.memo[1].stages[0] = Some(1);
            }
            if n % 7 == 3 {
                // As a draw that bound one stage and then failed.
                side.memo[0].keep[1].shader = 0x40;
                side.pend.binds += 1;
            }
        }
        barriers(l, &legacy_mix(&s, n as usize, 3));
        // (A list left open is dropped the same way.)
        if n % 3 != 0 {
            close(l);
        }
    }
    FAST.store(2, Relaxed);
    close(l);
    assert_eq!(release(l), 0);
    s.end();
    vvl_clean();
}
