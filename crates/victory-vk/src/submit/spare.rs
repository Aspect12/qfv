//! Memory the submitter uses again, so that a steady pump takes none from the
//! heap: the arrays of its submit infos ([`InfoPool`]), what [`Shared::release`]
//! builds a batch in ([`ReleaseSpare`]), and what a list's execution or a scratch
//! pool leaves in the retire queue ([`Retired`]).
//!
//! The infos matter most. They are filled by whoever pumps and were freed by the
//! `vk-qsub` thread, as the retire closures were by the watcher: each a block
//! that goes back to another thread's heap.
//!
//! [`Shared::release`]: super::Shared

use super::*;

/// One submit info of a queued `vkQueueSubmit2`, owning its arrays (the
/// `vk::SubmitInfo2` is built on the `vk-qsub` thread, H24).
#[derive(Default)]
pub(super) struct QsubInfo {
    pub waits: Vec<vk::SemaphoreSubmitInfo<'static>>,
    pub cbs: Vec<vk::CommandBufferSubmitInfo<'static>>,
    pub signals: Vec<vk::SemaphoreSubmitInfo<'static>>,
}

impl QsubInfo {
    /// The info over this one's arrays.
    pub fn info(&self) -> vk::SubmitInfo2<'_> {
        self.info_with(&self.cbs)
    }

    /// The same with other command buffers.
    pub fn info_with<'a>(
        &'a self,
        cbs: &'a [vk::CommandBufferSubmitInfo<'static>],
    ) -> vk::SubmitInfo2<'a> {
        vk::SubmitInfo2::default()
            .wait_semaphore_infos(&self.waits)
            .command_buffer_infos(cbs)
            .signal_semaphore_infos(&self.signals)
    }

    pub fn clear(&mut self) {
        self.waits.clear();
        self.cbs.clear();
        self.signals.clear();
    }

    pub fn push_cb(&mut self, cb: vk::CommandBuffer) {
        self.cbs
            .push(vk::CommandBufferSubmitInfo::default().command_buffer(cb));
    }
}

/// Infos and lists of them that no submission has. A leaf lock, held for a few
/// moves.
#[derive(Default)]
pub(super) struct InfoPool(Mutex<SpareInfos>);

#[derive(Default)]
struct SpareInfos {
    infos: Vec<QsubInfo>,
    lists: Vec<Vec<QsubInfo>>,
}

/// The most that are kept: the FIFO's usual peak of jobs and their infos.
const INFOS_MOST: usize = 256;
const LISTS_MOST: usize = 64;

impl InfoPool {
    /// A list of `n` empty infos.
    pub fn take(&self, n: usize) -> Vec<QsubInfo> {
        let mut s = lock(&self.0);
        let mut list = s.lists.pop().unwrap_or_default();
        let from = s.infos.len().saturating_sub(n);
        list.extend(s.infos.drain(from..));
        drop(s);
        list.resize_with(n, QsubInfo::default);
        list
    }

    /// A submission's infos, once Vulkan has them.
    pub fn give(&self, mut list: Vec<QsubInfo>) {
        list.iter_mut().for_each(QsubInfo::clear);
        let mut s = lock(&self.0);
        let room = INFOS_MOST - s.infos.len();
        s.infos.extend(list.drain(..list.len().min(room)));
        if s.lists.len() < LISTS_MOST {
            // (Any infos past the bound go here, under the lock: rare.)
            list.clear();
            s.lists.push(list);
        }
    }
}

/// What [`Shared::release`](super::Shared) builds a batch in; empty between two.
#[derive(Default)]
pub(super) struct ReleaseSpare {
    pub seen: Vec<u64>,
    pub refs: Vec<&'static Recorded>,
    pub sig_runs: Vec<usize>,
    pub extra: Vec<vk::CommandBuffer>,
    /// One an item; as many as the longest batch had (cleared by their next use).
    pub items: Vec<QsubInfo>,
    pub pre_waits: Vec<vk::SemaphoreSubmitInfo<'static>>,
    pub tags: Vec<crate::list::card_gap::waits::WaitOn>,
    pub bar: Vec<bool>,
    pub groups: Vec<(usize, usize)>,
    pub chunk_at: Vec<usize>,
    pub batch_cbs: Vec<vk::CommandBuffer>,
    pub ring_dma: Vec<(Scratch, u64)>,
}

impl ReleaseSpare {
    pub fn cleared(mut self) -> ReleaseSpare {
        self.seen.clear();
        self.refs.clear();
        self.sig_runs.clear();
        self.extra.clear();
        self.pre_waits.clear();
        self.tags.clear();
        self.bar.clear();
        self.groups.clear();
        self.chunk_at.clear();
        self.batch_cbs.clear();
        self.ring_dma.clear();
        self
    }
}

/// `v`'s memory for values of another lifetime (`A` and `B` are else the same).
/// (The standard library collects a vector's own iterator in place; if it ever
/// did not, this would allocate as before.)
pub(crate) fn reuse_vec<A, B>(mut v: Vec<A>) -> Vec<B> {
    v.clear();
    v.into_iter()
        .map(|_| -> B { unreachable!("cleared") })
        .collect()
}

pub(super) type RetireFn = Box<dyn FnOnce() + Send>;

/// Work of [`Retire`]. What every batch and every execution of a list leaves
/// is held in the queue itself, not in a closure on the heap.
pub(super) enum Retired {
    Run(RetireFn),
    /// A one-off command pool, back to where it came from.
    Pool(Arc<ScratchPools>, Scratch),
    /// An execution's hold on its list.
    Ran(Executable),
}

impl Retired {
    pub fn run(self) {
        match self {
            Retired::Run(f) => f(),
            Retired::Pool(pools, s) => pools.give_back(s),
            Retired::Ran(list) => drop(list),
        }
    }
}

/// [`ExecInner::pend`](super::ExecInner): a list's few segments are in the
/// list's own block.
pub(super) struct Pend {
    few: [[AtomicU64; 3]; Self::FEW],
    more: Box<[[AtomicU64; 3]]>,
}

impl Pend {
    const FEW: usize = 4;

    pub fn new(segments: usize) -> Pend {
        Pend {
            few: Default::default(),
            more: (Self::FEW..segments).map(|_| Default::default()).collect(),
        }
    }
}

impl std::ops::Index<usize> for Pend {
    type Output = [AtomicU64; 3];
    fn index(&self, seg: usize) -> &[AtomicU64; 3] {
        match seg.checked_sub(Self::FEW) {
            None => &self.few[seg],
            Some(i) => &self.more[i],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::submit::alloc_count::counted;
    use ash::vk::Handle;

    #[test]
    fn infos_come_back_empty_and_with_their_memory() {
        let pool = InfoPool::default();
        let round = |n: usize| {
            let mut list = pool.take(n);
            assert_eq!(list.len(), n);
            for (i, info) in list.iter_mut().enumerate() {
                assert!(info.waits.is_empty() && info.cbs.is_empty() && info.signals.is_empty());
                info.push_cb(vk::CommandBuffer::from_raw(i as u64 + 1));
                info.signals.push(sem(vk::Semaphore::null(), i as u64));
            }
            pool.give(list);
        };
        round(6);
        let ((), n) = counted(|| (1..=6).for_each(round));
        assert_eq!(n.allocs, 0);
    }

    #[test]
    fn infos_kept_are_bounded() {
        let pool = InfoPool::default();
        pool.give(pool.take(3 * INFOS_MOST));
        (0..2 * LISTS_MOST).for_each(|_| pool.give(Vec::new()));
        let s = lock(&pool.0);
        assert_eq!((s.infos.len(), s.lists.len()), (INFOS_MOST, LISTS_MOST));
    }

    #[test]
    fn references_reuse_their_vector() {
        let mut kept: Vec<&'static u64> = Vec::with_capacity(8);
        let (_, n) = counted(|| {
            for i in 0..10u64 {
                let mut refs: Vec<&u64> = std::mem::take(&mut kept);
                refs.push(&i);
                assert_eq!(*refs[0], i);
                kept = reuse_vec(refs);
            }
        });
        assert_eq!((n.allocs, kept.len()), (0, 0));
        assert!(kept.capacity() >= 8);
    }

    #[test]
    fn every_segment_has_its_own_values() {
        for n in [0, 1, 4, 5, 9] {
            let p = Pend::new(n);
            (0..n).for_each(|s| p[s][1].store(s as u64 + 1, Ordering::Relaxed));
            assert!((0..n).all(|s| p[s][1].load(Ordering::Relaxed) == s as u64 + 1));
        }
    }
}
