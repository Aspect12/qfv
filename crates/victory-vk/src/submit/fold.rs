//! What the submitter asks the card for less of: folded title signals
//! (`VICTORY_VK_SIGNAL_FOLD`) and empty preludes left out
//! (`VICTORY_VK_SKIP_EMPTY_PRELUDE`), both on unless `=0`.
//!
//! **Empty preludes.** Each batch opens a command buffer for what a release
//! may put ahead of its lists. A merged pump's followers
//! ([`crate::submit_pump`]) run no memory half, so theirs mostly stays empty,
//! as does one whose dirty textures were all put off. Such a buffer orders
//! nothing (no barrier in it) and is left out; the first item's info keeps the
//! waits. Nor do other queues wait for it: it wrote nothing.
//!
//! **Signals.** A title `Signal` is a store between two full barriers. In a
//! row on one queue they share the outer two, with a compute barrier between
//! the stores, so the title still sees them arrive in its order. The run goes
//! at the end of the submit info ahead of it, which then signals the last
//! signal's value: a timeline wait for an earlier one is met by it. No wait
//! moves ahead of earlier work, as only signals that wait for nothing join.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use ash::vk;

use crate::submit_core::{Planned, Work};

/// A switch that is on unless its variable says `0` or `off`, or what the
/// glue's in-run A/B (or a test) said last.
struct Switch {
    name: &'static str,
    /// 0: the environment decides; 1: off; 2: on.
    set: AtomicU8,
    env: OnceLock<bool>,
}

impl Switch {
    const fn new(name: &'static str) -> Switch {
        Switch {
            name,
            set: AtomicU8::new(0),
            env: OnceLock::new(),
        }
    }

    fn on(&self) -> bool {
        match self.set.load(Relaxed) {
            1 => false,
            2 => true,
            _ => *self.env.get_or_init(|| {
                !matches!(
                    std::env::var(self.name).as_deref().map(str::trim),
                    Ok("0") | Ok("off")
                )
            }),
        }
    }

    fn set(&self, on: bool) {
        self.set.store(if on { 2 } else { 1 }, Relaxed);
    }
}

static SKIP_EMPTY: Switch = Switch::new("VICTORY_VK_SKIP_EMPTY_PRELUDE");
static FOLD: Switch = Switch::new("VICTORY_VK_SIGNAL_FOLD");

pub(crate) fn skip_empty_on() -> bool {
    SKIP_EMPTY.on()
}

pub(crate) fn fold_on() -> bool {
    FOLD.on()
}

/// Sets whether empty preludes are left out (an in-run A/B, tests).
pub fn set_skip_empty_prelude(on: bool) {
    SKIP_EMPTY.set(on);
}

/// Sets the folding of signals (an in-run A/B, tests).
pub fn set_signal_fold(on: bool) {
    FOLD.set(on);
}

/// `[preludes sent, preludes left out, signal command buffers, signals]`
/// since the last line.
static DIAG: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn note_prelude(empty: bool) {
    DIAG[usize::from(empty)].fetch_add(1, Relaxed);
}

pub(crate) fn note_signals(n: usize) {
    DIAG[2].fetch_add(1, Relaxed);
    DIAG[3].fetch_add(n as u64, Relaxed);
}

/// [`DIAG`] as it is.
#[cfg(test)]
pub(crate) fn counts() -> [u64; 4] {
    std::array::from_fn(|i| DIAG[i].load(Relaxed))
}

/// The 10 s submit line's part (zeroes it).
pub(crate) fn report() -> String {
    let d: [u64; 4] = std::array::from_fn(|i| DIAG[i].swap(0, Relaxed));
    format!(
        "skip_empty={} preludes={} empty_preludes={} fold={} signal_cbs={} signals={}",
        skip_empty_on(),
        d[0],
        d[1],
        fold_on(),
        d[2],
        d[3]
    )
}

/// Per item, how many signals from it on share its command buffer: 0 for an
/// item that is no signal, or one that an earlier item's buffer holds. Into
/// `out`, whatever was there.
pub(crate) fn runs(items: &[Planned], fold: bool, out: &mut Vec<usize>) {
    let signal = |p: &Planned| matches!(p.item.work, Work::Signal { .. });
    out.clear();
    out.resize(items.len(), 0);
    let mut i = 0;
    while i < items.len() {
        if !signal(&items[i]) {
            i += 1;
            continue;
        }
        let more = items[i + 1..]
            .iter()
            .take_while(|p| fold && signal(p) && p.wait.is_none())
            .count();
        out[i] = 1 + more;
        i += 1 + more;
    }
}

/// Records a run's `stores` (slot address, value), in order.
pub(crate) fn record_signals(
    d: &ash::Device,
    cb: vk::CommandBuffer,
    writer: &crate::list::ValueWriter,
    fold: bool,
    stores: impl Iterator<Item = (vk::DeviceAddress, u64)>,
) {
    use vk::AccessFlags2 as A;
    use vk::PipelineStageFlags2 as S;
    let barrier = |src: (S, A), dst: (S, A)| {
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(src.0)
            .src_access_mask(src.1)
            .dst_stage_mask(dst.0)
            .dst_access_mask(dst.1)];
        // SAFETY: `cb` is recording, outside a render pass.
        unsafe { d.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&mb)) };
    };
    let store = (S::COMPUTE_SHADER, A::SHADER_READ | A::SHADER_WRITE);
    for (i, (gpu, value)) in stores.enumerate() {
        if i == 0 {
            barrier((S::ALL_COMMANDS, A::MEMORY_WRITE), store);
        } else {
            barrier((S::COMPUTE_SHADER, A::SHADER_WRITE), store);
        }
        writer.record(d, cb, gpu, value, true);
    }
    // Folded, no merge barrier (`submit::merge_barrier`) goes ahead of the
    // run, so this one hands on the writes of all work before it too.
    let from = if fold {
        (S::ALL_COMMANDS, A::MEMORY_WRITE)
    } else {
        (S::COMPUTE_SHADER, A::SHADER_WRITE)
    };
    barrier(
        from,
        (
            S::ALL_COMMANDS | S::HOST,
            A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ,
        ),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::submit::FenceSlot;
    use crate::submit_core::Item;

    fn item(work: Work, wait: Option<(usize, u64)>) -> Planned {
        Planned {
            item: Item {
                cond: None,
                work,
                value: 1,
                queued_ms: 0,
                blocked: false,
                dumped: false,
            },
            wait,
        }
    }

    fn sig(wait: Option<(usize, u64)>) -> Planned {
        let slot = FenceSlot {
            id: 0,
            generation: 0,
            cpu: std::ptr::null(),
            gpu: 0,
        };
        item(Work::Signal { slot, value: 1 }, wait)
    }

    fn seg() -> Planned {
        item(Work::Segment { list: 1, seg: 0 }, None)
    }

    fn runs_of(items: &[Planned], fold: bool) -> Vec<usize> {
        let mut out = vec![7; 9];
        runs(items, fold, &mut out);
        out
    }

    #[test]
    fn signals_in_a_row_share_one_buffer() {
        let items = [seg(), sig(None), sig(None), seg(), sig(None)];
        assert_eq!(runs_of(&items, true), [0, 2, 0, 0, 1]);
        assert_eq!(runs_of(&items, false), [0, 1, 1, 0, 1]);
    }

    #[test]
    fn a_signal_that_waits_starts_a_run_and_never_joins_one() {
        let items = [sig(Some((1, 4))), sig(None), sig(Some((1, 5))), sig(None)];
        assert_eq!(runs_of(&items, true), [2, 0, 2, 0]);
    }
}
