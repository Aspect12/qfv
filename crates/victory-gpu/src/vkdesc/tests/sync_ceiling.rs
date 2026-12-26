//! The descriptor sync does not sleep behind a thread that the title's job
//! threads keep off the processors.

use super::*;
use crate::descriptor::ceiling::tests::{OFF, STARVED, starve};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// How long a starved thread is off its processor (3 to 10 ms in a drive's
/// kernel traces).
const AWAY: Duration = Duration::from_millis(7);

struct Stops<'a>(&'a AtomicBool);

impl Drop for Stops<'_> {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

/// A null buffer view no other has the words of: an entry of the views' table.
fn new_view(handle: u64, n: u32) {
    let desc = [41, 1, 0x1688, 0, n, 0x5151, 1, 0, 0, 0];
    crate::descriptor::create_srv(dev(), std::ptr::null(), &desc, handle);
}

// Low threads make views (the views' table) and copy them (the reverse map's
// shards) as the title's streaming thread does, while this one syncs records
// that it has not seen before. With the ceiling off a sync sleeps for as long as
// the holder is away from its processor; with it on no holder ever is.
#[test]
fn gpu_vk_a_sync_does_not_sleep_behind_a_starved_thread() {
    const SYNCS: usize = 40;
    if !in_vk_with(&[("VICTORY_VK_GPU_DESC_XLAT", "0")]) {
        return;
    }
    // (Made before the heap: the engine watches the heap's memory.)
    let _ = backend();
    let mem = victory_vk::platform::host_alloc(MIB, false).expect("heap memory");
    let views = make_heap(0, 1024, true, Some(mem.ptr as usize));
    let cpu = make_heap(0, 256, false, None);
    let data = (title() + 0x60000) as u64;
    let made = AtomicU64::new(1);
    let next = || made.fetch_add(1, Relaxed) as u32;
    for i in 0..4 {
        create_cbv(views.handle(600 + i), data + u64::from(i) * 256, 256);
    }
    // The records that the syncs find, made before: this thread takes the table's
    // lock in the sync alone, and does not fall into step with the others.
    let records: Vec<[u8; 32]> = (0..2 * SYNCS)
        .map(|_| {
            new_view(cpu.handle(100), next());
            record_at(cpu.handle(100))
        })
        .collect();
    let run = |records: &[[u8; 32]]| {
        STARVED.store(0, Relaxed);
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for low in 0..2u32 {
                let (stop, next) = (&stop, &next);
                let (mine, to) = (cpu.handle(low), views.handle(610 + low));
                let from: [u64; 4] = std::array::from_fn(|i| views.handle(600 + i as u32));
                s.spawn(move || {
                    starve(AWAY);
                    let mut k = 0;
                    while !stop.load(Relaxed) {
                        k += 1;
                        new_view(mine, next());
                        // (Another record each time: not a copy of the same.)
                        copy_simple(1, to, from[k % 4], 0);
                        std::thread::sleep(Duration::from_micros(300));
                    }
                });
            }
            // (Also if an assertion fails here: the scope waits for them.)
            let _stops = Stops(&stop);
            let mut took = Vec::new();
            for (i, &record) in records.iter().enumerate() {
                let at = views.handle(i as u32);
                write_raw(at, record);
                INJECTED_CPU_WRITES
                    .lock()
                    .unwrap()
                    .push(Range::new(at & !0xfff, 0x1000));
                std::thread::sleep(Duration::from_micros(700));
                let (t, before) = (Instant::now(), counts());
                crate::descriptor::sync_heaps();
                took.push(t.elapsed());
                let got = since(before);
                assert_eq!(got.raw_slots, 1, "slot {i}, {record:x?}: {got:?}");
            }
            took.sort_unstable();
            (took[took.len() / 2], took[took.len() - 1])
        })
    };
    OFF.store(true, Relaxed);
    let (p50_off, max_off) = run(&records[..SYNCS]);
    let starved_off = STARVED.load(Relaxed);
    OFF.store(false, Relaxed);
    let (p50_on, max_on) = run(&records[SYNCS..]);
    let starved_on = STARVED.load(Relaxed);
    eprintln!(
        "{SYNCS} syncs beside two starved threads: ceiling off p50 {p50_off:?} max {max_off:?} \
         ({starved_off} times away with a lock), on p50 {p50_on:?} max {max_on:?} ({starved_on})"
    );
    assert!(starved_off > 0 && max_off >= AWAY / 2, "{max_off:?}");
    assert_eq!(starved_on, 0, "a holder ran below the job threads");
    drop((views, cpu));
    vvl_clean();
}
