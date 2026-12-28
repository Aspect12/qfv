//! `VICTORY_VK_FILL_LANE` (on; `=0` off): the bytes of many newly backed pages
//! go to the card while their bind lands.
//!
//! **Why.** A prelude filled new pages through the pool's addresses, so the
//! copies could not begin before the bind had landed. In run 3022 the binds of
//! large bursts took 15 to 23 ms on an idle card, and the 3.7 to 5.8 ms of copies
//! came after them, with the whole frame behind.
//!
//! **What.** The backings are plain memory: each block gets a buffer of its own
//! over all of it, made at its first such fill, and the copies go there, on the
//! ring DMA's queue and timeline (`submit::Shared::ring_dma`). No bind is needed
//! for that. The batch waits for the bind and for the copies, which now run beside
//! each other.
//!
//! **Why it is sound.**
//! - The backing is out of the free list, which it is in only once the card is
//!   done with every address that showed it ([`hold`](super::hold)): nothing
//!   reads or writes the memory meanwhile.
//! - The pushes, zero fills and moves stay in the prelude, which waits for the
//!   copies as every queue's next batch does for the ring timeline. So a push to
//!   a page filled by the same release comes after its fill, and the wait makes
//!   the bytes visible through the pool's buffer (both are buffers over the same
//!   memory: consistent aliases).
//! - The prelude still counts as one that writes: other queues wait for it, and
//!   through it for the bind.
//! - The staging and the blocks are held to the epoch of the batch that waits.

use ash::vk;
use victory_mem::{Backing, PAGE};

use super::{PageMap, SparsePool, block_bytes};
use crate::device::Device;
use crate::mem::release::RingCopies;

/// The fewest pages (4 MiB) worth a submission of their own.
pub(crate) const MIN: usize = 64;

/// Tests of either way: 1 off, 2 on.
#[cfg(test)]
pub(crate) static FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub(crate) fn on() -> bool {
    #[cfg(test)]
    match FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {}
        v => return v == 2,
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::hold::on_unless_off("VICTORY_VK_FILL_LANE"))
}

/// Each block's buffer (null: none yet), by block.
#[derive(Default)]
pub(super) struct Buffers {
    of: Vec<vk::Buffer>,
    /// One could not be made: no more are asked for.
    refused: bool,
}

impl Buffers {
    /// Block `i` goes: its buffer, for the caller to destroy.
    pub(super) fn take(&mut self, i: usize) -> Option<vk::Buffer> {
        let b = std::mem::take(self.of.get_mut(i)?);
        (b != vk::Buffer::null()).then_some(b)
    }

    pub(super) fn drain(&mut self) -> impl Iterator<Item = vk::Buffer> + '_ {
        self.of.drain(..).filter(|&b| b != vk::Buffer::null())
    }
}

/// One copy from staging to the pool's address `dst`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fill {
    pub src: vk::Buffer,
    pub src_offset: u64,
    pub dst: u64,
    pub len: u64,
}

impl SparsePool {
    #[cfg(test)]
    pub(super) fn fill_buffer_of(&self, block: u32) -> vk::Buffer {
        self.fill.of[block as usize]
    }

    /// The buffer over block `i`.
    fn block_buffer(&mut self, dev: &Device, i: u32) -> Option<vk::Buffer> {
        let i = i as usize;
        let memory = (*self.blocks.get(i)?)?;
        if let Some(&b) = self.fill.of.get(i)
            && b != vk::Buffer::null()
        {
            return Some(b);
        }
        if self.fill.refused {
            return None;
        }
        let d = &dev.device;
        let mut share = [0u32; 3];
        let bci = dev.share_copy_lane(
            vk::BufferCreateInfo::default()
                .size(block_bytes())
                .usage(vk::BufferUsageFlags::TRANSFER_DST),
            &mut share,
        );
        // SAFETY: valid create info; destroyed with the block, or below.
        let made = unsafe { d.create_buffer(&bci, None) };
        let bound = made.ok().and_then(|b| {
            // SAFETY: our buffer, bound once, to memory of a type and a size
            // that it takes.
            let ok = unsafe {
                let req = d.get_buffer_memory_requirements(b);
                req.memory_type_bits & (1 << self.memory_type) != 0
                    && req.size <= block_bytes()
                    && d.bind_buffer_memory(b, memory, 0).is_ok()
            };
            if !ok {
                // SAFETY: ours, never used.
                unsafe { d.destroy_buffer(b, None) };
            }
            ok.then_some(b)
        });
        let Some(b) = bound else {
            self.fill.refused = true;
            tracing::warn!("vk: no buffer over a sparse block; fills stay in the prelude");
            return None;
        };
        if self.fill.of.len() <= i {
            self.fill.of.resize(i + 1, vk::Buffer::null());
        }
        self.fill.of[i] = b;
        Some(b)
    }

    /// `fills` as copies into the blocks themselves; `at`: the backing behind
    /// each pool address in them. `None` if a block has no buffer.
    pub(crate) fn fill_copies(
        &mut self,
        dev: &Device,
        fills: &[Fill],
        at: &PageMap<Backing>,
    ) -> Option<Vec<RingCopies>> {
        let mut out: Vec<RingCopies> = Vec::new();
        for f in fills {
            debug_assert!(f.dst % PAGE == 0 && f.len % PAGE == 0, "whole pages");
            for k in 0..f.len / PAGE {
                let b = *at.get(&(f.dst + k * PAGE))?;
                let dst = self.block_buffer(dev, b.block)?;
                let r = vk::BufferCopy {
                    src_offset: f.src_offset + k * PAGE,
                    dst_offset: u64::from(b.page) * PAGE,
                    size: PAGE,
                };
                let same = out.last_mut().filter(|c| c.src == f.src && c.dst == dst);
                let Some(c) = same else {
                    out.push(RingCopies {
                        src: f.src,
                        dst,
                        regions: vec![r],
                    });
                    continue;
                };
                match c.regions.last_mut() {
                    Some(l)
                        if l.src_offset + l.size == r.src_offset
                            && l.dst_offset + l.size == r.dst_offset =>
                    {
                        l.size += PAGE;
                    }
                    _ => c.regions.push(r),
                }
            }
        }
        Some(out)
    }
}
