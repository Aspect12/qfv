//! The coordinator's mip calls (the residency update, the swap-in, the
//! release) driven by a stand-in title on the card: what they leave in the
//! slots, and what they cost the thread that makes them.

use super::*;
use crate::test_card::{backend, in_vk_with, title, vvl_clean};

/// Textures of a job, classes they are of, and the levels of each class.
const TEXTURES: usize = 64;
const CLASSES: usize = 24;
const LEVELS: u32 = 7;

static SLOTS_AT: AtomicU64 = AtomicU64::new(0);
static NEXT_VIEW: AtomicU64 = AtomicU64::new(0);
static TEXTURES_AT: AtomicU64 = AtomicU64::new(0);
static NEXT_TEXTURE: AtomicU64 = AtomicU64::new(0);
/// Reads asked of the title's reader, landed by [`land_all`].
static ASKED_READS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

extern "system" fn none(_: u64, _: u64, _: u64, _: u64) -> u64 {
    0
}
extern "system" fn round_size(bytes: u64) -> u64 {
    (bytes + 0xFFFF) & !0xFFFF
}
extern "system" fn first_arg(a: u64) -> u64 {
    a
}
extern "system" fn read(_: u64, _: u64, to: u64, _: u64, size: u64) -> u64 {
    ASKED_READS.lock().unwrap().push((to, size));
    0
}
/// The stand-in title's texture: 0x50 bytes, then its view (0x20) and the
/// view's parameters (0x20).
extern "system" fn create_texture(
    _: u64,
    desc: u64,
    _: u64,
    _: u64,
    placement: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
) -> u64 {
    let at = (TEXTURES_AT.load(Ordering::Relaxed)
        + 0x90 * NEXT_TEXTURE.fetch_add(1, Ordering::Relaxed)) as usize;
    // SAFETY: a texture of the test's table, the class's description.
    unsafe {
        put::<[u8; 16]>(at + 0x38, get(desc as usize));
        put::<u64>(at + 0x18, get(placement as usize + 0x10));
        put::<u32>(at + 8, 1);
        let view = at + 0x50;
        put::<u64>(at + 0x28, view as u64);
        put::<u64>(view + 8, at as u64);
        let params = at + 0x70;
        put::<u32>(params, 2);
        put::<u32>(params + 8, LEVELS);
        write_view(view as u64, at as u64, params as u64);
    }
    at as u64
}
extern "system" fn view_alloc(out: u64) -> u64 {
    let slot = SLOTS_AT.load(Ordering::Relaxed) + 32 * NEXT_VIEW.fetch_add(1, Ordering::Relaxed);
    // SAFETY: the caller's room for the slot.
    unsafe { put::<u64>(out as usize, slot) };
    out
}
extern "system" fn view_desc(out: u64, srv: u64) -> u64 {
    // SAFETY: blocks of 64 and 40 bytes; the stand-in's two are laid out alike.
    unsafe { put::<[u8; 40]>(out as usize, get(srv as usize)) };
    out
}
extern "system" fn d3d_desc(out: u64, desc: u64, _: u64, _: u64) -> u64 {
    let d = desc as usize;
    // SAFETY: the title's description, room for the words.
    unsafe {
        let mut w = [0u32; 14];
        w[0] = 3;
        w[4] = u32::from(get::<u16>(d));
        w[6] = u32::from(get::<u16>(d + 2));
        w[7] = u32::from(get::<u16>(d + 4)) | u32::from(get::<u8>(d + 0xA)) << 16;
        w[8] = u32::from(get::<u8>(d + 7));
        w[9] = 1;
        w[11] = 0x109;
        put(out as usize, w);
    }
    out
}
extern "system" fn set_min_mip(texture: u64, mode: u64, first: u64) -> u64 {
    // SAFETY: the stand-in's texture.
    rewrite_view(unsafe { get(texture as usize + 0x28) }, first, mode)
}
extern "system" fn slot_set_min_mip(index: u64, first: u64) -> u64 {
    // SAFETY: the stand-in's slots.
    let texture = unsafe { get::<u64>(get::<usize>(at().m.globals.slots) + 16 * index as usize) };
    set_min_mip(texture, 2, first)
}

/// Memory of the stand-in title, for the process's life.
fn leak(bytes: usize) -> usize {
    Box::leak(vec![0u64; bytes.div_ceil(8)].into_boxed_slice()).as_ptr() as usize
}

struct Title {
    job: usize,
    entries: usize,
    texinfos: usize,
}

/// The stand-in title: its calls are this test's functions (the image is at
/// 0), its classes textures of BC7 and BC1 of many sizes.
fn stand_in(count: usize) -> Title {
    let mut m = *game::mips("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .expect("the table");
    let none = none as *const () as usize;
    let c = &mut m.calls;
    for f in [
        &mut c.pool_release,
        &mut c.file_offset,
        &mut c.file_object,
        &mut c.issued_seq,
        &mut c.take_storage,
        &mut c.release_ref,
        &mut c.level_bytes,
        &mut c.requested_bytes,
        &mut c.push_free,
        &mut c.create_srv,
        &mut c.create_placed_srv,
        &mut c.publish_record,
    ] {
        *f = none;
    }
    c.round_size = round_size as *const () as usize;
    c.name_hash = first_arg as *const () as usize;
    c.read = read as *const () as usize;
    c.create_texture = create_texture as *const () as usize;
    c.set_min_mip = set_min_mip as *const () as usize;
    c.slot_set_min_mip = slot_set_min_mip as *const () as usize;
    c.d3d_desc = d3d_desc as *const () as usize;
    c.view_alloc = view_alloc as *const () as usize;
    c.view_desc = view_desc as *const () as usize;
    let slots = leak(16 * count);
    let g = &mut m.globals;
    g.classes = leak(56 * CLASSES);
    g.slots = leak(8);
    g.jobs_pending = leak(8);
    g.jobs_reading = leak(8);
    g.jobs_reading_tail = leak(8);
    g.tracked = leak(8);
    g.files = leak(8 * 256);
    g.readback_hash = u64::MAX;
    TEXTURES_AT.store(leak(0x90 * count) as u64, Ordering::Relaxed);
    let job = leak(0x90);
    let ring = leak(0x20);
    let entries = leak(16 * (count + 1));
    let texinfos = leak(8 * count);
    // SAFETY: the memory made above.
    unsafe {
        put(g.slots, slots);
        put(ring, entries);
        put(ring + 0x10, count as u32 + 1);
        put(job + 0x60, ring);
        for k in 0..CLASSES {
            let class = g.classes + 56 * k;
            let (w, h) = (256u16 << (k % 2), 256u16 << (k / 2 % 2));
            let (w, h) = (w - 4 * (k as u16 / 8), h - 4 * (k as u16 / 4 % 2));
            let format = if k % 3 == 0 { 71u8 } else { 98 };
            put(class, k as u32);
            // Every set whole; every other class moves its view late.
            put(
                class + 4,
                LEVELS | 7 << 24 | if k % 2 == 0 { 0x800_0000u32 } else { 0 },
            );
            let d = class + 8;
            put(d, w);
            put(d + 2, h);
            put(d + 4, 1u16);
            put(d + 6, 1u8);
            put(d + 7, format);
            put(d + 0xA, LEVELS as u8);
            // Pages of the set from each entry on (more than its bytes).
            for e in 0..LEVELS as usize {
                let pages = 32 + ((2 * u32::from(w) * u32::from(h)) >> (2 * e)) / 4096;
                if e < 4 {
                    put(class + 32 + 2 * e, pages as u16);
                }
            }
            put(class + 40, 1u16);
            put(class + 44, 256u32 << 10);
        }
        for i in 0..count {
            put(texinfos + 8 * i, (i % CLASSES) as u32);
            put(texinfos + 8 * i + 6, i as u16);
        }
    }
    let m: &'static game::Mips = Box::leak(Box::new(m));
    assert!(
        AT.set(At {
            m,
            base: 0,
            tls_index: 0
        })
        .is_ok()
    );
    Title {
        job,
        entries,
        texinfos,
    }
}

impl Title {
    /// The job of entries `from..to`, each from `cur` levels to `w`.
    fn job(&self, from: usize, to: usize, cur: u32, w: u32) {
        // SAFETY: the stand-in's job.
        unsafe {
            for i in from..to {
                let e = self.entries + 16 * i;
                put(
                    e,
                    (self.texinfos + 8 * i) as u64 | u64::from(cur) | u64::from(w) << 61,
                );
                put(e + 8, 0u64);
            }
            put(self.job + 0x68, from as u32);
            put(self.job + 0x6C, to as u32);
            let pending = at().m.globals.jobs_pending;
            put(pending, self.job);
            put(self.job, 0u64);
            put(at().m.globals.jobs_reading, 0u64);
        }
    }
    fn entry(&self, i: usize) -> (u64, u64) {
        (
            (self.texinfos + 8 * i) as u64,
            (self.entries + 16 * i) as u64,
        )
    }
    fn handle(&self, i: usize) -> u64 {
        memory(at().slot(self.texinfos + 8 * i).texture())
    }
}

/// Every read asked for lands.
fn land_all() {
    for (at, len) in std::mem::take(&mut *ASKED_READS.lock().unwrap()) {
        // SAFETY: the layer's memory for the read.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0x5A, len as usize) };
        layer::landed(at as usize, len as usize, true);
    }
}

/// Waits until the texture of `handle` shows its levels from `first` on.
fn wait_shown(handle: u64, first: u32) {
    let start = std::time::Instant::now();
    loop {
        let shown = layer::with_mips_ref(|m| {
            layer::record_ref(m, handle)
                .ok()
                .and_then(|r| r.shown.as_ref().map(|s| (s.first, s.whole)))
        });
        if shown == Some((first, true)) {
            return;
        }
        assert!(start.elapsed().as_secs() < 5, "{handle:#x}: {shown:?}");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn title_heap() -> u64 {
    #[repr(C)]
    struct Placed([u32; 4], u64, u64);
    let at = title() + (9 << 20);
    let count = 4096u32;
    let desc = Placed([0, count, 1, 0], at as u64, u64::from(count) * 32);
    let mut out: crate::object::This = std::ptr::null();
    let made = crate::descriptor::create_heap(
        std::ptr::null(),
        (&raw const desc).cast(),
        &crate::descriptor::HEAP_IIDS[0],
        &mut out,
    );
    assert_eq!(made, 0);
    at as u64
}

/// The title's recording threads while the coordinator works: each copies the
/// textures' slots, one at a time, to places of its own in the heap.
struct Recorders(std::sync::Arc<AtomicBool>, Vec<std::thread::JoinHandle<()>>);

impl Recorders {
    fn start(n: usize, textures: usize) -> Recorders {
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let of = |t: usize| {
            let stop = stop.clone();
            move || {
                let slots = SLOTS_AT.load(Ordering::Relaxed);
                let mut i = t * 97;
                while !stop.load(Ordering::Relaxed) {
                    i += 1;
                    crate::descriptor::copy_simple(
                        std::ptr::null(),
                        1,
                        slots + 32 * (2600 + 128 * t + i % 128) as u64,
                        slots + 32 * (i % textures) as u64,
                        0,
                    );
                }
            }
        };
        let threads = (0..n).map(|t| std::thread::spawn(of(t))).collect();
        Recorders(stop, threads)
    }
}

impl Drop for Recorders {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
        for t in self.1.drain(..) {
            let _ = t.join();
        }
    }
}

/// What the coordinator pays for a job of 64 textures, by call, and what the
/// next submit's sync pays after it. Run it with `VICTORY_MIPS_BENCH=<rounds>`
/// for figures worth reading, and with `VICTORY_MIPS_BENCH_TEXTURES` (to 1024),
/// `VICTORY_MIPS_BENCH_RECORDERS` (threads that copy the slots meanwhile) and
/// `VICTORY_MIPS_BENCH_HELP=1` (the background sync, which tests have not).
#[test]
fn gpu_vk_mips_the_coordinators_calls_and_what_they_cost() {
    if !in_vk_with(&[]) {
        return;
    }
    let rounds: usize = std::env::var("VICTORY_MIPS_BENCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let count = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let textures = count("VICTORY_MIPS_BENCH_TEXTURES", TEXTURES).clamp(TEXTURES, 1024);
    let recorders = count("VICTORY_MIPS_BENCH_RECORDERS", 0).min(8);
    let helped = count("VICTORY_MIPS_BENCH_HELP", 0) != 0;
    backend();
    crate::vk_tex::register();
    // SAFETY: this thread; at the locks' ceiling, as the title's is.
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
        SetThreadPriority(GetCurrentThread(), 15);
    }
    SLOTS_AT.store(title_heap(), Ordering::Relaxed);
    let title = stand_in(textures);
    layer::start();
    // The view table of a run: views of other textures.
    let mut elsewhere = [[0u32; 8]; 1];
    let mut words = [0u32; 14];
    (words[0], words[6], words[7], words[8], words[9]) = (3, 256, 1 | 7 << 16, 98, 1);
    for k in 0..12_000u32 {
        words[4] = 256 + k % 37;
        let handle = layer::HANDLE | 0x7ab0 << 24 | u64::from(k + 0x10_0000);
        let mut view = [0u32; 16];
        (view[0], view[1], view[2], view[5]) = (98, 4, 0x1688, 7);
        (view[10], view[11], view[15]) = (handle as u32, (handle >> 32) as u32, 3);
        crate::descriptor::create_placed_srv(
            std::ptr::null(),
            &words,
            &view,
            elsewhere[0].as_mut_ptr() as u64,
        );
    }
    let mut times: [Vec<f64>; 5] = Default::default();
    let timed = |out: &mut Vec<f64>, f: &mut dyn FnMut()| {
        let t = std::time::Instant::now();
        f();
        out.push(t.elapsed().as_secs_f64() * 1e6);
    };
    // The first residency, then up and down by a level.
    let mut cur = 0u32;
    let path = [4u32, 5, 6, 7, 6, 5];
    let stop = std::sync::Arc::new(AtomicBool::new(!helped));
    let helper = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                crate::descriptor::late_mirror::help_for_test();
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        })
    };
    for r in 0..=rounds {
        let w = path[r % path.len()];
        title.job(0, textures, cur, w);
        timed(&mut times[usize::from(cur != 0)], &mut || {
            residency_update(title.job as u64);
        });
        land_all();
        // The worker has shown the new handles by the swap-in, or not.
        if cur != 0 && r % 4 < 2 {
            let first = LEVELS - w;
            for i in 0..textures {
                // SAFETY: the job's entry: the new handle.
                wait_shown(unsafe { get(title.entry(i).1 as usize + 8) }, first);
            }
        }
        let beside = Recorders::start(if cur == 0 { 0 } else { recorders }, textures);
        timed(&mut times[2], &mut || {
            for i in 0..textures {
                let (texinfo, entry) = title.entry(i);
                swap_in(texinfo, entry);
            }
        });
        drop(beside);
        timed(&mut times[4], &mut || crate::descriptor::sync_heaps());
        for i in 0..textures {
            wait_shown(title.handle(i), LEVELS - w);
        }
        crate::frame::pass_for_test(3);
        if cur != 0 {
            timed(&mut times[3], &mut || {
                for i in 0..textures {
                    let (texinfo, entry) = title.entry(i);
                    release_levels(texinfo, entry);
                }
            });
        }
        crate::frame::pass_for_test(60);
        cur = w;
    }
    stop.store(true, Ordering::Relaxed);
    helper.join().unwrap();
    for (name, t) in [
        "first_residency",
        "residency_update",
        "swap_in",
        "release_levels",
        "the sync after swap_in",
    ]
    .iter()
    .zip(&mut times)
    {
        t.sort_by(f64::total_cmp);
        crate::test_card::not_checked(&format!(
            "{name} of {textures}: p10 {:.1} median {:.1} p90 {:.1} max {:.1} us ({} jobs)",
            t[t.len() / 10],
            t[t.len() / 2],
            t[t.len() * 9 / 10],
            t[t.len() - 1],
            t.len()
        ));
    }
    crate::test_card::not_checked(&layer::times_line());
    parts_of_a_view_write(&title);
    vvl_clean();
}

/// The view slot of texture `i` and its record.
fn view_slot(title: &Title, i: usize) -> u64 {
    let texture = at().slot(title.texinfos + 8 * i).texture() as usize;
    // SAFETY: the stand-in's texture and view.
    unsafe { get(get::<usize>(texture + 0x28) + 0x18) }
}

/// How many card slots name `handle`'s texture `id`.
fn named(handle: u64, id: u64) -> u32 {
    crate::vkdesc::slots_naming(&[(crate::vk_tex::TexKey::Handle(handle), id)])[0]
}

/// With the retire helper held where it stands: when `release_levels` returns
/// no card slot names a handle it gave back, each texture's slot names its
/// new handle, and the old image is alive still (so no slot, and no list, can
/// have named a freed one). A view written again as it stands is left alone,
/// one the title wrote over itself is not.
#[test]
fn gpu_vk_mips_no_slot_names_a_released_handle() {
    if !in_vk_with(&[]) {
        return;
    }
    backend();
    crate::vk_tex::register();
    SLOTS_AT.store(title_heap(), Ordering::Relaxed);
    let title = stand_in(TEXTURES);
    layer::start();
    let texture_of = |h: u64| {
        crate::vk_tex::global()
            .lookup(&crate::vk_tex::TexKey::Handle(h))
            .expect("a texture")
    };
    let mut cur = 0;
    for w in [4u32, 6, 7, 5] {
        layer::retire::HOLD.store(true, Ordering::Relaxed);
        title.job(0, TEXTURES, cur, w);
        residency_update(title.job as u64);
        land_all();
        let mut old = Vec::new();
        for i in 0..TEXTURES {
            if cur != 0 {
                let t = texture_of(title.handle(i));
                old.push((
                    title.handle(i),
                    t.id(),
                    std::sync::Arc::downgrade(&t.texture()),
                ));
            }
            let (texinfo, entry) = title.entry(i);
            swap_in(texinfo, entry);
        }
        crate::descriptor::sync_heaps();
        for i in 0..TEXTURES {
            wait_shown(title.handle(i), LEVELS - w);
        }
        for (i, (handle, id, image)) in old.iter().enumerate() {
            let (texinfo, entry) = title.entry(i);
            release_levels(texinfo, entry);
            assert_eq!(named(*handle, *id), 0, "no slot names what was released");
            assert!(crate::vk_tex::mips::texture(*handle).is_none());
            assert!(image.strong_count() > 0, "nothing of it is freed yet");
            let now = title.handle(i);
            assert_ne!(now, *handle);
            assert_eq!(
                named(now, texture_of(now).id()),
                1,
                "its slot is the new handle's"
            );
        }
        layer::retire::HOLD.store(false, Ordering::Relaxed);
        let start = std::time::Instant::now();
        while layer::retire::waiting() > 0 {
            assert!(start.elapsed().as_secs() < 5);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        crate::frame::pass_for_test(100);
        cur = w;
    }
    // The same view again: nothing is written. The title's own bytes over it
    // (its null, as `desc_texture_srv_set_min_mip` copies one): written.
    let slot = view_slot(&title, 3);
    let texture = at().slot(title.texinfos + 24).texture();
    let first = u64::from(LEVELS - cur);
    set_min_mip(texture, 2, first);
    let record = crate::descriptor::record_words(slot);
    let stood = layer::VIEWS_STOOD.load(Ordering::Relaxed);
    set_min_mip(texture, 2, first);
    let on = u64::from(layer::batch_views());
    assert_eq!(layer::VIEWS_STOOD.load(Ordering::Relaxed), stood + on);
    // SAFETY: the test heap's slot.
    unsafe { put(slot as usize, [0u32; 8]) };
    set_min_mip(texture, 2, first);
    assert_eq!(crate::descriptor::record_words(slot), record);
    // Another level, and back.
    set_min_mip(texture, 2, first + 1);
    assert_ne!(crate::descriptor::record_words(slot), record);
    set_min_mip(texture, 2, first);
    assert_eq!(crate::descriptor::record_words(slot), record);
    assert_eq!(layer::VIEWS_STOOD.load(Ordering::Relaxed), stood + on);
    vvl_clean();
}

/// What one view write is made of: the entry of a view not seen before, the
/// words of one seen, and both with the card's slot written.
fn parts_of_a_view_write(title: &Title) {
    let mut own = [0u32; 8];
    let own = own.as_mut_ptr() as u64;
    let write = |i: usize, first: u32, slot: u64| {
        let tex = at().slot(title.texinfos + 8 * i).texture() as usize;
        let mut resource = Block::<56>::new();
        at().d3d_desc(&mut resource, tex + 0x38, 8);
        let handle = memory(tex as u64);
        let mut view = [0u32; 16];
        (view[0], view[1], view[2]) = (resource.get32(32), 4, 0x1688);
        (view[4], view[5]) = (first, LEVELS - first);
        (view[10], view[11], view[15]) = (handle as u32, (handle >> 32) as u32, 3);
        crate::descriptor::create_placed_srv(
            std::ptr::null(),
            resource.at() as *const _,
            &view,
            slot,
        );
    };
    let each = |name: &str, f: &dyn Fn(usize)| {
        let t = std::time::Instant::now();
        for i in 0..TEXTURES {
            f(i);
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / TEXTURES as f64;
        crate::test_card::not_checked(&format!("{name}: {us:.2} us each"));
    };
    let slot = |i: usize| SLOTS_AT.load(Ordering::Relaxed) + 32 * (2000 + i as u64);
    each("a new entry, no card slot", &|i| write(i, 6, own));
    each("a known entry, no card slot", &|i| write(i, 6, own));
    each("a new entry, an empty card slot", &|i| write(i, 5, slot(i)));
    each("a known entry, the card slot again", &|i| {
        write(i, 5, slot(i))
    });
    each("another known view over it", &|i| write(i, 6, slot(i)));
    each("and back", &|i| write(i, 5, slot(i)));
}

/// The card's slot at title slot `slot`.
fn slot_index(slot: u64) -> u32 {
    crate::descriptor::shader_slot(slot).expect("the heap's").1
}

/// The mip hooks leave their host descriptors for the next submit: the record is
/// in the slot at once, the card's slot names what it named, and after the sync
/// each slot, and each copy the title made of one meanwhile, names what its
/// record says; a slot the title gave to something else keeps that.
#[test]
fn gpu_vk_mips_a_late_view_is_there_at_the_submit() {
    if !in_vk_with(&[]) {
        return;
    }
    if !crate::descriptor::late_mirror::on() {
        return;
    }
    let b = backend();
    crate::vk_tex::register();
    SLOTS_AT.store(title_heap(), Ordering::Relaxed);
    let title = stand_in(TEXTURES);
    layer::start();
    let image_at = |slot: u64| b.views.slot_image(slot_index(slot)).map(|(i, _)| i);
    let image_of = |i: usize| {
        crate::vk_tex::global()
            .lookup(&crate::vk_tex::TexKey::Handle(title.handle(i)))
            .expect("a texture")
            .texture()
            .image
    };
    let spare = |i: usize| SLOTS_AT.load(Ordering::Relaxed) + 32 * (3000 + i as u64);
    let pending = crate::descriptor::late_mirror::pending;
    let mut cur = 0;
    for w in [4u32, 6, 7, 5] {
        title.job(0, TEXTURES, cur, w);
        residency_update(title.job as u64);
        land_all();
        for i in 0..TEXTURES {
            // SAFETY: the job's entry, or its texture's first handle.
            let new = unsafe { get(title.entry(i).1 as usize + 8) };
            wait_shown(if cur == 0 { title.handle(i) } else { new }, LEVELS - w);
        }
        let before: Vec<_> = (0..TEXTURES)
            .map(|i| crate::descriptor::record_words(view_slot(&title, i)))
            .collect();
        for i in 0..TEXTURES {
            let (texinfo, entry) = title.entry(i);
            swap_in(texinfo, entry);
        }
        assert!(pending() > 0, "the hooks left their views");
        for i in 0..TEXTURES {
            let slot = view_slot(&title, i);
            if i % 2 == 1 {
                // (Not a class whose view moves late.)
                assert_ne!(crate::descriptor::record_words(slot), before[i]);
            }
            // The title copies the slot on before anything is mirrored.
            crate::descriptor::copy_simple(std::ptr::null(), 1, spare(i), slot, 0);
        }
        // A slot written as another view meanwhile: a null of the title's own.
        let lost = view_slot(&title, 1);
        // SAFETY: the test heap's slot.
        let kept: [u32; 8] = unsafe { get(lost as usize) };
        let mut buffer = [0u32; 4];
        (buffer[0], buffer[2]) = (0x1_0000, 256);
        crate::descriptor::create_cbv(std::ptr::null(), &buffer, lost);
        crate::descriptor::sync_heaps();
        assert_eq!(pending(), 0);
        assert_eq!(image_at(lost), None, "the constant buffer stays");
        // SAFETY: as above.
        unsafe { put(lost as usize, kept) };
        crate::vkdesc::mirror(
            crate::descriptor::shader_slot(lost).unwrap().0,
            slot_index(lost),
            lost,
        );
        // A view too young for a slot in use waits for its gate.
        let start = std::time::Instant::now();
        for i in 0..TEXTURES {
            let (slot, copy) = (view_slot(&title, i), spare(i));
            while [slot, copy].iter().any(|&s| {
                cur == 0 && image_at(s).is_none() || i % 2 == 1 && image_at(s) != Some(image_of(i))
            }) {
                assert!(
                    start.elapsed().as_secs() < 5,
                    "texture {i} to {w}: {:?} {:?}, not {:?}",
                    image_at(slot),
                    image_at(copy),
                    image_of(i)
                );
                crate::vk_tex::global().adopt_step();
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        for i in 0..if cur == 0 { 0 } else { TEXTURES } {
            let (texinfo, entry) = title.entry(i);
            release_levels(texinfo, entry);
        }
        crate::descriptor::sync_heaps();
        for i in 0..TEXTURES {
            assert_eq!(
                crate::descriptor::record_words(view_slot(&title, i))[0],
                crate::descriptor::VIEW_TAG
            );
        }
        crate::frame::pass_for_test(100);
        cur = w;
    }
    vvl_clean();
}

/// Threads that mirror the queue beside the hooks and beside one another, with
/// submits between: no slot is left out, and each names its last record.
#[test]
fn gpu_vk_mips_late_views_with_the_background_beside() {
    if !in_vk_with(&[]) {
        return;
    }
    let b = backend();
    crate::vk_tex::register();
    SLOTS_AT.store(title_heap(), Ordering::Relaxed);
    let title = stand_in(TEXTURES);
    layer::start();
    title.job(0, TEXTURES, 0, 7);
    residency_update(title.job as u64);
    land_all();
    for i in 0..TEXTURES {
        let (texinfo, entry) = title.entry(i);
        swap_in(texinfo, entry);
        wait_shown(title.handle(i), 0);
    }
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let helpers: Vec<_> = (0..3)
        .map(|_| {
            let stop = stop.clone();
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    crate::descriptor::late_mirror::help_for_test();
                    std::thread::yield_now();
                }
            })
        })
        .collect();
    for r in 0..200u32 {
        for i in 0..TEXTURES {
            let texture = at().slot(title.texinfos + 8 * i).texture();
            for k in 0..3 {
                set_min_mip(texture, 2, u64::from((r + k + i as u32) % LEVELS));
            }
        }
        crate::descriptor::sync_heaps();
        assert_eq!(crate::descriptor::late_mirror::pending(), 0);
        for i in 0..TEXTURES {
            let slot = view_slot(&title, i);
            let (heap, index) = crate::descriptor::shader_slot(slot).unwrap();
            // What the slot last saw is its record.
            // SAFETY: the test heap's slot.
            let record: [u8; 12] = unsafe { get(slot as usize) };
            assert!(
                !crate::vkdesc::sync_record_with_snap(heap, index, &record, None),
                "round {r}: slot {index} was left behind its record"
            );
            assert!(b.views.slot_image(index).is_some());
        }
    }
    stop.store(true, Ordering::Relaxed);
    for h in helpers {
        h.join().unwrap();
    }
    vvl_clean();
}
