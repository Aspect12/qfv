//! `VICTORY_VK_SPARSE_SPARES` (blocks, 8; `0`: none): blocks of the sparse pool
//! made ahead of need, on a thread of their own.
//!
//! **Why.** A pool that grows made each block with `vkAllocateMemory` in the
//! release that needed it, with the pool's and the submitter's locks held. A
//! release that backs a thousand new pages needs sixteen, and a card near its
//! budget takes milliseconds for one: `back` took up to 8.8 ms of a release and
//! 51 ms of a frame (run 2886).
//!
//! **How.** The first block that the pool lacks is made in place, as before, and
//! starts the thread `vk-sparse-spare`, which keeps this many in stock. Each
//! block taken asks for another. Near the budget none are made, and those in
//! stock go back to the driver
//! ([`reclaim_and_take`](super::SparsePool::reclaim_and_take)).

use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use ash::vk;

use crate::mem::VramPressure;

/// The stock. None in tests: a thread that is still making one as the process
/// ends would crash it.
fn target() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        if cfg!(test) {
            0
        } else {
            parse(std::env::var("VICTORY_VK_SPARSE_SPARES").ok().as_deref())
        }
    })
}

fn parse(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some("off") => 0,
        v => v.and_then(|v| v.parse().ok()).unwrap_or(8).min(64),
    }
}

#[derive(Default)]
struct Stock {
    blocks: Vec<vk::DeviceMemory>,
    want: bool,
    stop: bool,
}

#[derive(Default)]
struct Shared {
    stock: Mutex<Stock>,
    wake: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Stock> {
        self.stock.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The thread: makes blocks up to `target` whenever some are wanted.
    fn run(&self, target: usize, make: impl Fn() -> Option<vk::DeviceMemory>) {
        let mut s = self.lock();
        while !s.stop {
            if !s.want || s.blocks.len() >= target {
                s.want = false;
                s = self.wake.wait(s).unwrap_or_else(PoisonError::into_inner);
                continue;
            }
            drop(s);
            let made = (crate::mem::vram_pressure() < VramPressure::High)
                .then(&make)
                .flatten();
            s = self.lock();
            match made {
                Some(m) => s.blocks.push(m),
                // No room: the pool makes its own and says what failed.
                None => s.want = false,
            }
        }
    }
}

struct Maker {
    shared: Arc<Shared>,
    thread: std::thread::JoinHandle<()>,
}

#[derive(Default)]
pub(super) struct Spares(Option<Maker>);

impl Spares {
    pub(super) fn take(&self) -> Option<vk::DeviceMemory> {
        self.0.as_ref()?.shared.lock().blocks.pop()
    }

    /// Fills the stock, beside the caller.
    pub(super) fn want(&mut self, device: &ash::Device, memory_type: u32) {
        if target() == 0 {
            return;
        }
        let device = device.clone();
        self.want_with(target(), move || {
            super::new_block_memory(&device, memory_type).ok()
        });
    }

    fn want_with(
        &mut self,
        target: usize,
        make: impl Fn() -> Option<vk::DeviceMemory> + Send + 'static,
    ) {
        if self.0.is_none() {
            let shared = Arc::<Shared>::default();
            let its = shared.clone();
            self.0 = std::thread::Builder::new()
                .name("vk-sparse-spare".into())
                .spawn(move || its.run(target, make))
                .ok()
                .map(|thread| Maker { shared, thread });
        }
        if let Some(m) = &self.0 {
            m.shared.lock().want = true;
            m.shared.wake.notify_one();
        }
    }

    /// The whole stock, for the driver.
    pub(super) fn drain(&self) -> Vec<vk::DeviceMemory> {
        self.0.as_ref().map_or_else(Vec::new, |m| {
            let mut s = m.shared.lock();
            s.want = false;
            std::mem::take(&mut s.blocks)
        })
    }

    /// Ends the thread; what it made and nobody took.
    pub(super) fn close(&mut self) -> Vec<vk::DeviceMemory> {
        let Some(m) = self.0.take() else {
            return Vec::new();
        };
        m.shared.lock().stop = true;
        m.shared.wake.notify_one();
        // (One that panicked has nothing in its hands.)
        let _ = m.thread.join();
        std::mem::take(&mut m.shared.lock().blocks)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use ash::vk::Handle;

    use super::*;

    #[test]
    fn vk_cpu_sparse_spares_values() {
        assert_eq!(parse(None), 8);
        assert_eq!(parse(Some("x")), 8);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("off")), 0);
        assert_eq!(parse(Some(" 3 ")), 3);
        assert_eq!(parse(Some("1000")), 64);
    }

    #[test]
    fn vk_cpu_sparse_spares_are_made_once_wanted_and_all_given_back() {
        let shared = Arc::<Shared>::default();
        shared.lock().want = true;
        // The third fails: the maker stops asking until it is wanted again.
        let made = Arc::new(AtomicU64::new(0));
        let (its, n) = (shared.clone(), made.clone());
        let thread = std::thread::spawn(move || {
            its.run(4, || {
                let i = n.fetch_add(1, Relaxed) + 1;
                (i != 3).then(|| vk::DeviceMemory::from_raw(i))
            });
        });
        let spares = Spares(Some(Maker { shared, thread }));
        // (With another test holding the card at its budget nothing is made.)
        let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while made.load(Relaxed) < 3 && std::time::Instant::now() < end {
            spares.0.as_ref().unwrap().shared.wake.notify_one();
            std::thread::yield_now();
        }
        let mut spares = spares;
        let mut got: Vec<u64> = spares.take().into_iter().map(Handle::as_raw).collect();
        got.extend(spares.close().into_iter().map(Handle::as_raw));
        got.sort_unstable();
        let n = made.load(Relaxed);
        let want: Vec<u64> = (1..=n).filter(|&i| i != 3).collect();
        assert_eq!(got, want, "none lost, none twice");
        assert!(spares.take().is_none());
        assert!(Spares::default().close().is_empty());
    }

    /// On the card: the thread's blocks are real, are all handed back, and the
    /// thread is gone by the time the device could be.
    #[test]
    fn vk_gpu_sparse_spares_are_made_beside_the_caller() {
        let Some(k) = crate::testkit::Kit::for_test() else {
            return;
        };
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let ty = k.dev.memory_type(!0, local).expect("card memory");
        let mut s = Spares::default();
        let device = k.dev.device.clone();
        s.want_with(2, move || super::super::new_block_memory(&device, ty).ok());
        let mut got = Vec::new();
        let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
        // (Near the budget none are made: another test may say it is.)
        while got.len() < 3 && std::time::Instant::now() < end {
            got.extend(s.take());
            s.0.as_ref().unwrap().shared.lock().want = true;
            s.0.as_ref().unwrap().shared.wake.notify_one();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        got.extend(s.drain());
        got.extend(s.close());
        assert!(got.len() >= 3, "{} made", got.len());
        for m in got {
            crate::vram::mem_freed(m);
            crate::vram::freed(crate::vram::Site::Sparse, super::super::block_bytes());
            // SAFETY: made above, never bound.
            unsafe { k.dev.device.free_memory(m, None) };
        }
        k.vvl_check().unwrap();
    }
}
