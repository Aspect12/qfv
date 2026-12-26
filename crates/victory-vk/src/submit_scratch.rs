//! The submitter's own command pools (a release's prelude, fence stores, the
//! ring's DMA, `run_item`), recycled through `Retire`.
//!
//! **Made ready ahead** (`VICTORY_VK_SCRATCH_AHEAD`, on; `=0`: at the take). A
//! release began with `vkResetCommandPool` and `vkBeginCommandBuffer`, two or
//! three times over, on `vk-pipe-submit` with the card waiting: calls that the
//! driver takes a lock for. Now a pool whose work has passed goes to
//! `vk-scratch`, which resets it and begins as many of its buffers as it used
//! last time. The take hands those out as they are. A pool that is not ready in
//! time is reset by the take, as before.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use ash::vk;

use crate::error::{Error, Result};
use crate::submit::DevRef;

fn ahead_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VK_SCRATCH_AHEAD").map_or(true, |v| v.trim() != "0"))
}

/// The most buffers of a pool begun ahead.
const READY_MOST: usize = 4;

/// A one-off command pool. Whoever has it is the only one that uses it.
pub(crate) struct Scratch {
    pool: vk::CommandPool,
    cbs: Vec<vk::CommandBuffer>,
    used: usize,
    /// The first ones of `cbs`, begun already.
    ready: usize,
    /// Nothing recorded since the last reset.
    clean: bool,
    /// The pool's queue family: graphics; Wave 10D the copy lane's
    /// (`Queues::transfer_family`) for items on the copy lane when that is
    /// another family; Wave 17B the compute-only family's for preludes and
    /// items on the compute timeline under `async_compute`.
    family: u32,
}

impl Scratch {
    /// The next command buffer, begun (`ONE_TIME_SUBMIT`).
    pub(crate) fn next(&mut self, d: &ash::Device) -> Result<vk::CommandBuffer> {
        let at = self.used;
        if at >= self.ready {
            self.begin(d, at)?;
        }
        self.used += 1;
        self.clean = false;
        Ok(self.cbs[at])
    }

    /// Begins buffer `at`, the one after the last there or one of those.
    fn begin(&mut self, d: &ash::Device, at: usize) -> Result<()> {
        if at == self.cbs.len() {
            let ci = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: our pool, ours alone.
            let cb = unsafe { d.allocate_command_buffers(&ci) }
                .map_err(|r| Error::vk("vkAllocateCommandBuffers (submit)", r))?[0];
            self.cbs.push(cb);
        }
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: fresh or reset with the pool; not in use (retired).
        unsafe { d.begin_command_buffer(self.cbs[at], &info) }
            .map_err(|r| Error::vk("vkBeginCommandBuffer (submit)", r))
    }

    fn reset(&mut self, d: &ash::Device) -> Result<()> {
        // SAFETY: retired: nothing of it is pending on the card.
        unsafe { d.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()) }
            .map_err(|r| Error::vk("vkResetCommandPool (submit)", r))?;
        (self.used, self.ready, self.clean) = (0, 0, true);
        Ok(())
    }

    /// Reset, with the buffers begun that it is likely to be asked for.
    fn make_ready(&mut self, d: &ash::Device) -> Result<()> {
        let want = self.used.min(READY_MOST);
        self.reset(d)?;
        for at in 0..want {
            self.begin(d, at)?;
            self.ready = at + 1;
        }
        Ok(())
    }
}

#[derive(Default)]
struct Pools {
    free: Vec<Scratch>,
    /// For the thread.
    passed: Vec<Scratch>,
    /// The thread runs.
    runs: bool,
    stop: bool,
}

/// The pools that nobody has.
pub(crate) struct ScratchPools {
    dev: DevRef,
    pools: Mutex<Pools>,
    wake: Condvar,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl ScratchPools {
    pub(crate) fn new(dev: DevRef) -> Arc<ScratchPools> {
        Self::with(dev, ahead_on())
    }

    fn with(dev: DevRef, ahead: bool) -> Arc<ScratchPools> {
        let s = Arc::new(ScratchPools {
            dev,
            pools: Mutex::default(),
            wake: Condvar::new(),
            thread: Mutex::new(None),
        });
        if ahead {
            let me = s.clone();
            let made = std::thread::Builder::new()
                .name("vk-scratch".into())
                .spawn(move || me.run());
            // Without it every take resets its pool.
            lock(&s.pools).runs = made.is_ok();
            *lock(&s.thread) = made.ok();
        }
        s
    }

    fn run(&self) {
        crate::set_current_thread_priority(2);
        loop {
            // Its calls hold the driver's locks.
            crate::feed_prio::apply_shared(2);
            let mut s = {
                let mut p = lock(&self.pools);
                loop {
                    if p.stop {
                        return;
                    }
                    if let Some(s) = p.passed.pop() {
                        break s;
                    }
                    p = self.wake.wait(p).unwrap_or_else(PoisonError::into_inner);
                }
            };
            if let Err(e) = s.make_ready(&self.dev.device) {
                // The take tries again, and has someone to tell.
                s.clean = false;
                tracing::warn!(error = %e, "vk: a scratch pool was not made ready");
            }
            lock(&self.pools).free.push(s);
        }
    }

    /// A pool of `family`, reset.
    pub(crate) fn take(&self, family: u32) -> Result<Scratch> {
        let d = &self.dev.device;
        let found = {
            let mut p = lock(&self.pools);
            let of = |v: &[Scratch], clean: bool| {
                v.iter()
                    .rposition(|s| s.family == family && s.clean >= clean)
            };
            if let Some(i) = of(&p.free, true).or_else(|| of(&p.free, false)) {
                Some(p.free.swap_remove(i))
            } else {
                of(&p.passed, false).map(|i| p.passed.swap_remove(i))
            }
        };
        if let Some(mut s) = found {
            if !s.clean {
                s.reset(d)?;
            }
            return Ok(s);
        }
        let ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(family);
        // SAFETY: valid create info; destroyed by `destroy`.
        let pool = unsafe { d.create_command_pool(&ci, None) }
            .map_err(|r| Error::vk("vkCreateCommandPool (submit)", r))?;
        Ok(Scratch {
            pool,
            cbs: Vec::new(),
            used: 0,
            ready: 0,
            clean: true,
            family,
        })
    }

    /// The card is done with all that `s` recorded.
    pub(crate) fn give_back(&self, s: Scratch) {
        let mut p = lock(&self.pools);
        if p.runs {
            p.passed.push(s);
            drop(p);
            self.wake.notify_one();
        } else {
            p.free.push(s);
        }
    }

    /// Ends the thread. Pools given back later are reset by their take.
    pub(crate) fn stop(&self) {
        {
            let mut p = lock(&self.pools);
            (p.runs, p.stop) = (false, true);
        }
        self.wake.notify_all();
        if let Some(t) = lock(&self.thread).take() {
            let _ = t.join();
        }
    }

    /// Destroys every pool here (all idle).
    pub(crate) fn destroy(&self) {
        self.stop();
        let mut p = lock(&self.pools);
        let p = &mut *p;
        for s in p.free.drain(..).chain(p.passed.drain(..)) {
            // SAFETY: idle (the caller's); the pool owns its buffers.
            unsafe { self.dev.device.destroy_command_pool(s.pool, None) };
        }
    }
}

#[cfg(test)]
#[path = "submit_scratch_tests.rs"]
mod tests;
