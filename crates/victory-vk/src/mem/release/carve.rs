//! `VICTORY_VK_STAGE_CARVE` (on; `=0` off): the release's fills and copies cut
//! their staging out of larger pieces of the up ring.
//!
//! Each run took a piece of its own: the ring's lock, a look over its slabs and
//! a map entry a run, on the submitting thread, before a byte was copied. The
//! watcher holds that lock while it goes over every piece not yet passed, so a
//! surge of small pieces also made each take wait longer. Now a step takes a
//! piece of up to [`PIECE`] and cuts its runs out of it. Copies that follow one
//! another in both buffers are one region.

use ash::vk;

use super::{ALIGN, CopyOp};
use crate::mem::staging::{Direction, StagingRing, Ticket};

/// The most one piece takes: a slab's unused end is less than this.
const PIECE: u64 = 1 << 20;

pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_STAGE_CARVE").map_or(true, |v| v.trim() != "0"))
}

/// What is left of the last piece taken.
pub(super) struct Carve {
    on: bool,
    ptr: *mut u8,
    buffer: vk::Buffer,
    offset: u64,
    left: u64,
}

impl Carve {
    pub(super) fn new(on: bool) -> Carve {
        Carve {
            on,
            ptr: std::ptr::null_mut(),
            buffer: vk::Buffer::null(),
            offset: 0,
            left: 0,
        }
    }

    /// `len` bytes of the up ring: where to write them, their buffer and their
    /// offset in it. `budget`: the padded bytes this step still needs, these
    /// included. A new piece's ticket goes into `tickets`. `None`: the ring is
    /// full.
    pub(super) fn take(
        &mut self,
        ring: &StagingRing,
        len: u64,
        budget: u64,
        tickets: &mut Vec<Ticket>,
    ) -> Option<(*mut u8, vk::Buffer, u64)> {
        if !self.on {
            let s = ring.take(Direction::Up, len, ALIGN).ok()?;
            tickets.push(s.ticket);
            return Some((s.ptr, s.buffer, s.offset));
        }
        let padded = len.next_multiple_of(ALIGN);
        if self.left < padded {
            let want = budget.min(PIECE).max(padded);
            // A full ring may still have room for this one run.
            let s = ring
                .take(Direction::Up, want, ALIGN)
                .or_else(|_| ring.take(Direction::Up, padded, ALIGN))
                .ok()?;
            tickets.push(s.ticket);
            (self.ptr, self.buffer) = (s.ptr, s.buffer);
            (self.offset, self.left) = (s.offset, s.len);
        }
        let out = (self.ptr, self.buffer, self.offset);
        // SAFETY: `padded <= left`, the bytes of the piece from `ptr` on.
        self.ptr = unsafe { self.ptr.add(padded as usize) };
        self.offset += padded;
        self.left -= padded;
        Some(out)
    }

    /// Adds `c` to `copies`, as part of the last one if it goes on from there
    /// in both buffers.
    pub(super) fn push(&self, copies: &mut Vec<CopyOp>, c: CopyOp) {
        if self.on
            && let Some(l) = copies.last_mut()
            && l.src == c.src
            && l.src_offset + l.len == c.src_offset
            && l.dst_offset + l.len == c.dst_offset
        {
            l.len += c.len;
        } else {
            copies.push(c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Kit;

    /// Runs cut out of shared pieces never overlap, lie in the ring, and hold
    /// what was written; copies in a row are one region; a ring with no room
    /// for a piece still gives what it can.
    #[test]
    fn vk_gpu_p99_carved_runs_are_apart_and_joined_only_in_a_row() {
        let Some(k) = Kit::for_test() else { return };
        let ring = StagingRing::new(&k.dev, 4 << 20, 1).unwrap();
        for on in [true, false] {
            let mut carve = Carve::new(on);
            let (mut tickets, mut copies) = (Vec::new(), Vec::new());
            let lens: Vec<u64> = (0..200u64)
                .map(|i| 4096 * (1 + i * 7 % 4) + i % 3)
                .collect();
            let mut budget: u64 = lens.iter().map(|l| l.next_multiple_of(ALIGN)).sum();
            let (mut spans, mut at) = (Vec::new(), 0);
            for (i, &len) in lens.iter().enumerate() {
                let (ptr, src, src_offset) =
                    carve.take(&ring, len, budget, &mut tickets).expect("room");
                budget -= len.next_multiple_of(ALIGN);
                // SAFETY: `len` bytes of ours.
                unsafe { ptr.write_bytes(i as u8, len as usize) };
                spans.push((ptr as usize, len as usize, i as u8));
                // Every tenth run goes elsewhere.
                at += if i % 10 == 0 { 1 << 30 } else { 0 };
                let dst_offset = at;
                at += len;
                let op = CopyOp {
                    src,
                    src_offset,
                    dst_offset,
                    len,
                };
                carve.push(&mut copies, op);
            }
            for &(p, len, v) in &spans {
                // SAFETY: written above, and still ours.
                let b = unsafe { std::slice::from_raw_parts(p as *const u8, len) };
                assert!(b.iter().all(|&x| x == v), "overwritten by another run");
            }
            assert_eq!(copies.iter().map(|c| c.len).sum::<u64>(), lens.iter().sum());
            if on {
                assert!(tickets.len() <= 4, "{} takes", tickets.len());
                assert!(copies.len() < lens.len());
            } else {
                assert_eq!((tickets.len(), copies.len()), (lens.len(), lens.len()));
            }
            ring.cancel(&tickets);
            assert_eq!(ring.counts()[0].0, 0);
        }
        // All but 40 KiB held: no 1 MiB piece, but three runs of 12 KiB.
        let hog = ring
            .take(Direction::Up, (4 << 20) - (40 << 10), ALIGN)
            .unwrap();
        let (mut carve, mut tickets) = (Carve::new(true), Vec::new());
        let got = (0..9)
            .filter(|_| {
                let t = carve.take(&ring, 12 << 10, 2 << 20, &mut tickets);
                t.is_some()
            })
            .count();
        assert_eq!(got, 3);
        ring.cancel(&tickets);
        ring.cancel(&[hog.ticket]);
        ring.destroy(&k.dev);
        k.vvl_check().unwrap();
    }

    /// `n` runs of 4 to 16 KiB staged on the submitting thread (the takes, not
    /// the copies), with 6,000 pieces in flight and the watcher's `recycle`
    /// every 100 us: a piece each against carved. Release build,
    /// `vk_gpu_p99_bench_carve --ignored --nocapture`.
    #[test]
    #[ignore]
    fn vk_gpu_p99_bench_carve() {
        let Some(k) = Kit::for_test() else { return };
        let ring = StagingRing::new(&k.dev, 64 << 20, 8).unwrap();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let far = victory_mem::GpuEpoch([9, 0, 0]);
        let old: Vec<Ticket> = (0..6000)
            .map(|_| ring.take(Direction::Up, 4096, ALIGN).unwrap().ticket)
            .collect();
        ring.commit(&old, far);
        std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    ring.recycle(victory_mem::GpuEpoch([1, 0, 0]));
                    std::thread::sleep(std::time::Duration::from_micros(100));
                }
            });
            for n in [50u64, 300, 1000, 2500] {
                for on in [false, true] {
                    let mut us: Vec<f64> = (0..400)
                        .map(|_| {
                            let (mut c, mut t) = (Carve::new(on), Vec::new());
                            let len = |i: u64| 4096 * (1 + i % 4);
                            let mut budget = (0..n).map(len).sum::<u64>();
                            let t0 = std::time::Instant::now();
                            for i in 0..n {
                                std::hint::black_box(c.take(&ring, len(i), budget, &mut t));
                                budget -= len(i);
                            }
                            let e = t0.elapsed().as_secs_f64() * 1e6;
                            ring.cancel(&t);
                            e
                        })
                        .collect();
                    us.sort_by(f64::total_cmp);
                    println!(
                        "bench {n} runs, carved {on}: {:.0} us, p95 {:.0}, p99 {:.0}",
                        us[200], us[380], us[396]
                    );
                }
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        ring.destroy(&k.dev);
    }
}
