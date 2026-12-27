//! The card's executing time from GPU timestamps (`VICTORY_VK_BUSY_STAMPS`,
//! on unless `=0`).
//!
//! **Why** (vk-submit-idle, 12-20). The frame line's and the overlay's "GPU %
//! BUSY" was the share of wall time in which *anything of ours was queued*
//! (`submit::card_idle_ns`: items handed to Vulkan and not yet seen
//! complete, on any of the three queues). Work that waits on a semaphore,
//! on the copy lane or a sparse bind counts as busy there. On the autosave
//! screen it read 93 % while GPU Trace showed the card executing ~6 of 16.8
//! ms (NSIGHT-VK-GPU-TRACE-2026-12-20.md), and in the 4K drive it read ~93-98
//! % against nsys's GR active 76.8 %.
//!
//! **What.** Every submit info of `Shared::submit_infos` on the graphics
//! queue or the title's compute queue is bracketed by two pre-recorded
//! command buffers of this module: the first writes a `TOP_OF_PIPE`
//! timestamp before the info's command buffers (as the queue reaches them,
//! after the info's semaphore waits), the last an `ALL_COMMANDS` one after
//! them (once everything before it on the queue is done). So the pair is
//! `[the queue reached the info, the info's work done]`: semaphore waits and
//! an empty queue fall outside it; a begin written while earlier work still
//! runs lies inside that work's pair. The watcher harvests pairs that have landed, merges the
//! graphics and compute streams by start time and adds the union to
//! [`card_exec_ns`]: the time the card (its graphics engine, which runs both
//! queues) had work of ours executing.
//!
//! **Cost.** Two extra command buffers per submit info (~110 infos a frame
//! at the 4K drive), recorded once at start; one `vkGetQueryPoolResults`
//! per harvested pair on the watcher. No barrier, no wait, no extra submit.
//! The card pays 0.33-0.38 ms a frame for the command buffers (RTX 3070 Ti),
//! so only one frame in 16 is stamped ([`sample`],
//! `VICTORY_VK_BUSY_STAMPS_SAMPLE`; `=1`: every frame, `=0`: none).
//!
//! **Not counted:** the copy and ring lanes (copy engines), the background
//! compute queue (BCPack), items submitted outside `submit_infos` (the
//! non-FIFO `run_item` path, presents' own blits outside the FIFO). A
//! timestamp pair cannot see inside an info: barrier drains and starved SMs
//! inside it count as executing (as nsys's "GR active" does).
//!
//! **Soundness.** A stamp command buffer is submitted again only after its
//! previous pair was harvested, and a pair is harvested only once both
//! queries are available and the info's timeline value (when the call
//! signals one at or after it) has completed, or, without such a value, at a
//! watcher look after the one that first saw it available. Queries are
//! reset on the host (`hostQueryReset`, enabled in device.rs) before their
//! command buffers go out again. When a stream's ring is full the info goes
//! out unstamped (counted in `skipped`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use ash::vk;

use crate::error::{Error, Result};

mod sample;

use sample::{Role, Sampler, Share, Which};

/// Pairs per stream (each stream has `2 * SLOTS` command buffers and
/// queries). ~55 infos a frame per stream at the 4K drive: the ring turns
/// in ~18 frames, and pairs are harvested within a watcher look of landing.
const SLOTS: u32 = 1024;

/// The switch (on unless `=0` / `off`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("VICTORY_VK_BUSY_STAMPS")
                .as_deref()
                .map(str::trim),
            Ok("0") | Ok("off")
        )
    })
}

/// `VICTORY_VK_BUSY_STAMPS_SAMPLE`: one frame in this many is stamped
/// (default 16; 1: every frame; 0: none).
pub fn sample_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        parse_sample(
            std::env::var("VICTORY_VK_BUSY_STAMPS_SAMPLE")
                .ok()
                .as_deref(),
        )
    })
}

fn parse_sample(v: Option<&str>) -> u64 {
    match v.map(str::trim) {
        Some("off") => 0,
        v => v.and_then(|v| v.parse().ok()).unwrap_or(16),
    }
}

/// Executing time from the sampled frames; `None`: every frame is stamped,
/// and [`EXEC_NS`] has it.
static SHARE: Mutex<Option<Share>> = Mutex::new(None);

fn share() -> std::sync::MutexGuard<'static, Option<Share>> {
    SHARE.lock().unwrap_or_else(|e| e.into_inner())
}

/// ns the card had work of ours queued, since the start.
fn queued_ns() -> u64 {
    crate::submit::clock_ns().saturating_sub(crate::submit::card_idle_ns())
}

/// Nanoseconds the card had work of ours executing (the union over the
/// graphics and compute queues of the harvested pairs), since the start.
/// With sampled frames, the most that [`card_exec_ns`] has said.
static EXEC_NS: AtomicU64 = AtomicU64::new(0);
/// Infos stamped, infos sent unstamped (ring full), pairs harvested, pairs
/// thrown away (a timestamp out of order or over a second long).
static DIAG: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Nanoseconds the card had work of ours executing, since the start (0 with
/// the stamps off or unsupported). It never falls.
pub fn card_exec_ns() -> u64 {
    let sampled = share().map(|s| s.at(queued_ns()) as u64);
    match sampled {
        Some(ns) => ns.max(EXEC_NS.fetch_max(ns, Relaxed)),
        None => EXEC_NS.load(Relaxed),
    }
}

/// Whether the stamps run in this process now (a submitter made them, and
/// the in-run A/B has them on).
pub fn active() -> bool {
    ACTIVE.load(Relaxed) != 0 && SET.load(Relaxed) != 1
}
static ACTIVE: AtomicU64 = AtomicU64::new(0);

/// 0: the environment decides ([`on`], read once at the submitter's start);
/// 1: off; 2: on.
static SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets whether infos are stamped, from the glue's in-run A/B switch (each
/// release). Pairs already out are still harvested. With the stamps never
/// made (`VICTORY_VK_BUSY_STAMPS=0` at start), nothing changes.
pub fn set_busy_stamps(on: bool) {
    SET.store(if on { 2 } else { 1 }, Relaxed);
}

/// `stamped/skipped/harvested/dropped` since the last call (the 10 s
/// submit line).
pub(crate) fn report() -> String {
    let d: [u64; 4] = std::array::from_fn(|i| DIAG[i].swap(0, Relaxed));
    // Its lock is let go before `card_exec_ns` takes it again.
    let percent = share().map_or(100.0, |s| s.percent());
    format!(
        "on={} sample={} share={:.1}% stamped={} skipped={} harvested={} dropped={} exec_ms_total={:.0}",
        active(),
        sample_every(),
        percent,
        d[0],
        d[1],
        d[2],
        d[3],
        card_exec_ns() as f64 / 1e6
    )
}

/// A stamped info waiting for its pair.
#[derive(Clone, Copy, Debug)]
struct Pending {
    slot: u32,
    /// `(timeline index, value)`: the first title-timeline value the call
    /// signals at or after this info; its completion means the pair's
    /// command buffers are done.
    gate: Option<(usize, u64)>,
    /// Seen available at an earlier look (for pairs without a gate).
    seen: bool,
    /// What it is to a sampled window.
    role: Role,
}

/// One queue's stamps.
struct Stream {
    queue: vk::Queue,
    pool: vk::CommandPool,
    /// `[begin, end]` per slot.
    cbs: Vec<[vk::CommandBuffer; 2]>,
    /// The stream's first query (slot `s` uses `base + 2s` and `+1`).
    base: u32,
    next: u32,
    pending: VecDeque<Pending>,
    /// Harvested `(begin, end)` ticks, in queue order, not yet merged.
    done: VecDeque<(u64, u64)>,
    /// The gate of the last call to it (`None` in it: it had none).
    last: Option<Option<(usize, u64)>>,
}

struct Inner {
    streams: Vec<Stream>,
    /// The end (ticks) of the merged interval in progress, all of it
    /// already counted.
    cur: Option<u64>,
    /// Which frames are stamped; `None`: all.
    sampler: Option<Sampler>,
    /// The completed title-timeline values at the last harvest.
    completed: [u64; 3],
}

/// Adds `[b, e)` (fed in order of `b`) to the union whose counted part ends
/// at `cur`; returns the ticks it adds.
fn merge(cur: &mut Option<u64>, b: u64, e: u64) -> u64 {
    match *cur {
        Some(ce) if b <= ce => {
            if e > ce {
                *cur = Some(e);
                e - ce
            } else {
                0
            }
        }
        _ => {
            *cur = Some(e);
            e - b
        }
    }
}

/// One submitter's stamps.
pub(crate) struct Stamps {
    dev: ash::Device,
    query: vk::QueryPool,
    period_ns: f64,
    mask: u64,
    /// Presents handed out ([`Stamps::frame`]).
    frames: AtomicU64,
    inner: Mutex<Inner>,
}

impl Stamps {
    /// The stamps of `queues` (graphics first, then the compute queue when it
    /// is another queue), `None` when off, when a family has no timestamps,
    /// or a create call fails.
    pub(crate) fn new(dev: &crate::device::Device) -> Option<Stamps> {
        #[cfg(test)]
        let every = match tests::FORCE_SAMPLE.load(Relaxed) {
            u64::MAX => sample_every(),
            n => n,
        };
        #[cfg(not(test))]
        let every = sample_every();
        if !on() || every == 0 {
            return None;
        }
        match Stamps::make(dev, every) {
            Ok(s) => {
                ACTIVE.store(1, Relaxed);
                tracing::info!(
                    streams = s.inner.lock().map(|i| i.streams.len()).unwrap_or(0),
                    slots = SLOTS,
                    one_frame_in = every,
                    "vk: card executing time from GPU timestamps (VICTORY_VK_BUSY_STAMPS)"
                );
                Some(s)
            }
            Err(e) => {
                tracing::warn!(error = %e, "vk: busy stamps not made (VICTORY_VK_BUSY_STAMPS)");
                None
            }
        }
    }

    fn make(dev: &crate::device::Device, every: u64) -> Result<Stamps> {
        let d = &dev.device;
        // SAFETY: plain query.
        let families = unsafe {
            dev.instance
                .get_physical_device_queue_family_properties(dev.pdev)
        };
        let q = &dev.queues;
        let mut want = vec![(q.graphics, q.family)];
        if q.compute != q.graphics {
            want.push((q.compute, q.compute_family));
        }
        let mut bits = 64;
        for &(_, fam) in &want {
            let b = families
                .get(fam as usize)
                .map_or(0, |f| f.timestamp_valid_bits);
            if b == 0 {
                return Err(Error::Unsupported("timestamps on a title queue family"));
            }
            bits = bits.min(b);
        }
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let n = SLOTS * 2 * want.len() as u32;
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(n);
        // SAFETY: a valid create info; destroyed by `destroy`.
        let query = unsafe { d.create_query_pool(&ci, None) }
            .map_err(|r| Error::vk("vkCreateQueryPool (busy stamps)", r))?;
        // SAFETY: `hostQueryReset` is enabled (device.rs); the pool is new.
        unsafe { d.reset_query_pool(query, 0, n) };
        let mut streams: Vec<Stream> = Vec::new();
        let fail = |streams: Vec<Stream>, e: Error| {
            // SAFETY: nothing was submitted; ours.
            unsafe {
                for s in streams {
                    d.destroy_command_pool(s.pool, None);
                }
                d.destroy_query_pool(query, None);
            }
            Err(e)
        };
        for (i, &(queue, fam)) in want.iter().enumerate() {
            let pci = vk::CommandPoolCreateInfo::default().queue_family_index(fam);
            // SAFETY: a valid create info.
            let pool = match unsafe { d.create_command_pool(&pci, None) } {
                Ok(p) => p,
                Err(r) => return fail(streams, Error::vk("vkCreateCommandPool (busy stamps)", r)),
            };
            let ai = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(SLOTS * 2);
            // SAFETY: our pool.
            let raw = match unsafe { d.allocate_command_buffers(&ai) } {
                Ok(v) => v,
                Err(r) => {
                    // SAFETY: ours, unused.
                    unsafe { d.destroy_command_pool(pool, None) };
                    return fail(
                        streams,
                        Error::vk("vkAllocateCommandBuffers (busy stamps)", r),
                    );
                }
            };
            let base = SLOTS * 2 * i as u32;
            // Begin at TOP_OF_PIPE (written as the queue reaches the info,
            // after its waits; never a drain), end at ALL_COMMANDS (once all
            // work before it is done). t3 card bench `vk_gpu_busy_stamps_cost`
            // (64 overlapping fill items): off 5.29 ms, these 5.34, both
            // ALL_COMMANDS 5.35, empty buffers 5.40 (noise).
            let st = [
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
            ];
            for (k, &cb) in raw.iter().enumerate() {
                let bi = vk::CommandBufferBeginInfo::default();
                // SAFETY: a new command buffer of our pool, recorded once;
                // query `base + k` is in the pool. Reused (not
                // SIMULTANEOUS_USE) only after its last use completed.
                let r = unsafe {
                    d.begin_command_buffer(cb, &bi).and_then(|_| {
                        d.cmd_write_timestamp2(cb, st[k % 2], query, base + k as u32);
                        d.end_command_buffer(cb)
                    })
                };
                if let Err(r) = r {
                    // SAFETY: ours, never submitted.
                    unsafe { d.destroy_command_pool(pool, None) };
                    return fail(streams, Error::vk("recording a busy stamp", r));
                }
            }
            streams.push(Stream {
                queue,
                pool,
                cbs: raw.chunks_exact(2).map(|c| [c[0], c[1]]).collect(),
                base,
                next: 0,
                pending: VecDeque::new(),
                done: VecDeque::new(),
                last: None,
            });
        }
        *share() = (every > 1).then(|| Share::new(EXEC_NS.load(Relaxed), queued_ns()));
        Ok(Stamps {
            dev: d.clone(),
            query,
            period_ns: f64::from(dev.props.limits.timestamp_period),
            mask,
            frames: AtomicU64::new(0),
            inner: Mutex::new(Inner {
                streams,
                cur: None,
                sampler: (every > 1).then(|| Sampler::new(every)),
                completed: [0; 3],
            }),
        })
    }

    /// Whether a sampled window is open: it takes the card's idle time and the
    /// clocks' offset from the watcher's looks, which must be close then.
    pub(crate) fn measuring(&self) -> bool {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.sampler.as_ref().is_some_and(Sampler::open)
    }

    /// A present was handed out: the next frame's infos follow.
    pub(crate) fn frame(&self) {
        self.frames.fetch_add(1, Relaxed);
    }

    /// The stamped command-buffer lists of `infos` going to `queue` (`None`:
    /// not a stamped queue or frame, the infos go out as they are). `gate_of(i)`: the
    /// `(timeline, value)` info `i` signals on a title timeline, if any.
    /// Called right before the `vkQueueSubmit2` of those infos, under the
    /// queue's lock (the stamps' order on a queue is the submission order).
    pub(crate) fn stamp<'a>(
        &self,
        queue: vk::Queue,
        cbs: impl ExactSizeIterator<Item = &'a [vk::CommandBufferSubmitInfo<'static>]>,
        gate_of: impl Fn(usize) -> Option<(usize, u64)>,
    ) -> Option<Vec<Vec<vk::CommandBufferSubmitInfo<'static>>>> {
        let off = SET.load(Relaxed) == 1;
        if off && share().is_none() {
            return None;
        }
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Inner {
            streams,
            sampler,
            completed,
            ..
        } = &mut *g;
        let qi = streams.iter().position(|s| s.queue == queue)?;
        let n = cbs.len();
        let mut which = Which::All;
        let mut mark = false;
        if let Some(sm) = sampler {
            if off {
                sm.stop();
                which = Which::None;
            } else {
                // Queues whose last gate has passed run nothing now.
                let idle = |q: usize| match streams[q].last {
                    None => true,
                    Some(gate) => gate.is_some_and(|(t, v)| completed.get(t) >= Some(&v)),
                };
                (which, mark) = sm.call(qi, self.frames.load(Relaxed), streams.len(), idle);
            }
            streams[qi].last = Some((0..n).rev().find_map(&gate_of));
        }
        if which == Which::None {
            return None;
        }
        let s = &mut streams[qi];
        // Each info's gate: its own value or the first one after it.
        let mut gates: Vec<Option<(usize, u64)>> = (0..n).map(&gate_of).collect();
        for i in (0..n.saturating_sub(1)).rev() {
            if gates[i].is_none() {
                gates[i] = gates[i + 1];
            }
        }
        let mut out = Vec::with_capacity(n);
        for (i, list) in cbs.enumerate() {
            let full = s.pending.len() >= SLOTS as usize;
            if list.is_empty() || full || which == Which::None {
                if !list.is_empty() && full && which != Which::None {
                    DIAG[1].fetch_add(1, Relaxed);
                    if let Some(sm) = sampler {
                        sm.void();
                    }
                }
                out.push(list.to_vec());
                continue;
            }
            let slot = s.next;
            s.next = (s.next + 1) % SLOTS;
            let [b, e] = s.cbs[slot as usize];
            let mut v = Vec::with_capacity(list.len() + 2);
            v.push(vk::CommandBufferSubmitInfo::default().command_buffer(b));
            v.extend_from_slice(list);
            v.push(vk::CommandBufferSubmitInfo::default().command_buffer(e));
            out.push(v);
            s.pending.push_back(Pending {
                slot,
                gate: gates[i],
                seen: false,
                role: Role {
                    bound: which == Which::Bound,
                    mark,
                },
            });
            if std::mem::take(&mut mark)
                && let Some(sm) = sampler
            {
                sm.mark_sent();
            }
            DIAG[0].fetch_add(1, Relaxed);
            if which == Which::Bound {
                if let Some(sm) = sampler {
                    sm.bound_sent(qi);
                }
                which = Which::None;
            }
        }
        Some(out)
    }

    /// The watcher's look: harvests the pairs that have landed (`done`: the
    /// completed title-timeline values) and merges what both streams allow.
    pub(crate) fn harvest(&self, done: &[u64; 3]) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.completed = *done;
        let Inner {
            streams,
            cur,
            sampler,
            ..
        } = &mut *g;
        if let Some(sm) = sampler {
            sm.look(crate::submit::clock_ns(), crate::submit::card_idle_ns());
        }
        for (i, s) in streams.iter_mut().enumerate() {
            while let Some(p) = s.pending.front_mut() {
                let q = s.base + 2 * p.slot;
                // Per query `[timestamp, availability]` (ash: the slice's
                // length is the query count, its element size the stride).
                let mut data = [[0u64; 2]; 2];
                // SAFETY: two queries of our pool, 16 bytes each with
                // availability.
                let r = unsafe {
                    self.dev.get_query_pool_results(
                        self.query,
                        q,
                        &mut data[..],
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                    )
                };
                let avail = matches!(r, Ok(()) | Err(vk::Result::NOT_READY))
                    && data[0][1] != 0
                    && data[1][1] != 0;
                if !avail {
                    break;
                }
                let ready = match p.gate {
                    Some((t, v)) => done.get(t).is_some_and(|&d| d >= v),
                    None => std::mem::replace(&mut p.seen, true),
                };
                if !ready {
                    break;
                }
                let (b, e) = (data[0][0] & self.mask, data[1][0] & self.mask);
                // SAFETY: both queries landed and their command buffers are
                // done (above); reset on the host before their next use.
                unsafe { self.dev.reset_query_pool(self.query, q, 2) };
                let role = p.role;
                s.pending.pop_front();
                DIAG[2].fetch_add(1, Relaxed);
                let max_ticks = (1e9 / self.period_ns.max(1e-6)) as u64;
                let ok = e >= b && e - b <= max_ticks;
                if !ok {
                    DIAG[3].fetch_add(1, Relaxed);
                }
                if let Some(sm) = sampler {
                    let at = crate::submit::clock_ns() as f64 - e as f64 * self.period_ns;
                    sm.landed(i, role, ok.then_some((b, e)), at as i64);
                } else if ok {
                    s.done.push_back((b, e));
                }
            }
        }
        if let Some(sm) = sampler {
            let all_in = streams.iter().all(|s| s.pending.is_empty());
            if let Some(x) = sm.finish(all_in, self.period_ns)
                && let Some(s) = share().as_mut()
            {
                s.add(queued_ns(), x);
            }
            return;
        }
        // Merge by start: a stream may give its next interval only while
        // every other stream has a harvested one or nothing pending (an idle
        // stream holds nothing back). A stream stuck behind a far gate never
        // holds the other's harvest past a ring's worth.
        let mut add = 0u64;
        loop {
            let ok = streams
                .iter()
                .all(|s| !s.done.is_empty() || s.pending.is_empty())
                || streams.iter().any(|s| s.done.len() > SLOTS as usize);
            if !ok {
                break;
            }
            let Some(i) = streams
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.done.front().map(|f| (f.0, i)))
                .min()
                .map(|(_, i)| i)
            else {
                break;
            };
            let (b, e) = streams[i].done.pop_front().unwrap();
            add += merge(cur, b, e);
        }
        if add > 0 {
            EXEC_NS.fetch_add((add as f64 * self.period_ns) as u64, Relaxed);
        }
    }

    /// Pairs stamped and not yet harvested, all streams (tests).
    #[cfg(test)]
    pub(crate) fn pending_len(&self) -> usize {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.streams.iter().map(|s| s.pending.len()).sum()
    }

    /// Frees the pool and command buffers (every queue idle).
    pub(crate) fn destroy(&self) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the caller waited for every queue; ours.
        unsafe {
            for s in &g.streams {
                self.dev.destroy_command_pool(s.pool, None);
            }
            self.dev.destroy_query_pool(self.query, None);
        }
        ACTIVE.store(0, Relaxed);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// What a submitter made next takes for [`sample_every`] (`u64::MAX`: the
    /// environment's).
    pub(crate) static FORCE_SAMPLE: AtomicU64 = AtomicU64::new(u64::MAX);

    #[test]
    fn one_frame_in_16_is_stamped_unless_the_switch_says_otherwise() {
        assert_eq!(parse_sample(None), 16);
        assert_eq!(parse_sample(Some("junk")), 16);
        assert_eq!(parse_sample(Some(" 1 ")), 1);
        assert_eq!(parse_sample(Some("0")), 0);
        assert_eq!(parse_sample(Some("off")), 0);
    }

    /// The 10 s line reads the total while sampling (it once waited for the
    /// share's lock with that lock held).
    #[test]
    fn serial_the_report_can_be_made_while_sampling() {
        let was = share().replace(Share::new(0, 0));
        share().as_mut().unwrap().add(0, 0.5);
        let line = report();
        *share() = was;
        assert!(line.contains("share=50.0%"), "{line}");
    }

    /// Merging: overlapping, nested and touching intervals count once; a
    /// gap counts nothing.
    #[test]
    fn union_counts_overlap_once() {
        let mut cur = None;
        let mut iv = vec![
            (0u64, 10u64),
            (5, 12),
            (20, 30),
            (25, 26),
            (30, 31),
            (40, 40),
        ];
        iv.sort();
        let add: u64 = iv.into_iter().map(|(b, e)| merge(&mut cur, b, e)).sum();
        assert_eq!(add, 12 + 11);
        assert_eq!(cur, Some(40));
    }
}
