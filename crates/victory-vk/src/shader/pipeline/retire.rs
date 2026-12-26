//! Destroying retired pipelines a few at a time.
//!
//! An eviction sweep retires every pipeline that has gone cold since the
//! last one, and all of them come due in the same frame. The first sweep of
//! a drive retires about 1,460, and `vkDestroyPipeline` takes about 55 µs
//! (runs 2854, 2874, 2876): 80 to 90 ms on `vk-pipe-submit`, one frame of 85
//! to 114 ms each run.

use std::sync::OnceLock;

/// `VICTORY_VK_PIPE_DESTROY_FRAME`: the most pipelines destroyed in a frame
/// (8, about 0.5 ms; 0: no limit, as before).
pub(super) fn per_frame() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_VK_PIPE_DESTROY_FRAME")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(8);
        if n == 0 { usize::MAX } else { n }
    })
}

/// Takes at most `most` of `queue` that retired `wait` frames ago or more.
/// The rest stay for the frames after.
pub(super) fn take_due<T>(queue: &mut Vec<(u64, T)>, frame: u64, wait: u64, most: usize) -> Vec<T> {
    let mut due = Vec::new();
    let mut i = 0;
    while i < queue.len() && due.len() < most {
        if frame >= queue[i].0.saturating_add(wait) {
            due.push(queue.swap_remove(i).1);
        } else {
            i += 1;
        }
    }
    due
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_cpu_pipe_retire_takes_a_share_a_frame_and_none_early() {
        // A sweep of 20 at frame 100 and one pipeline at 110; 30 frames' wait.
        let mut q: Vec<(u64, u32)> = (0..20).map(|i| (100, i)).collect();
        q.push((110, 99));
        assert!(take_due(&mut q, 129, 30, 8).is_empty());
        let mut got = Vec::new();
        for (frame, n) in [(130, 8), (131, 8), (132, 4), (133, 0), (140, 1)] {
            let due = take_due(&mut q, frame, 30, 8);
            assert_eq!(due.len(), n, "frame {frame}");
            got.extend(due);
        }
        assert!(q.is_empty());
        got.sort_unstable();
        // Each once.
        assert_eq!(got, (0..20).chain([99]).collect::<Vec<_>>());
        // No limit: the whole sweep at once.
        let mut q: Vec<(u64, u32)> = (0..20).map(|i| (100, i)).collect();
        assert_eq!(take_due(&mut q, 130, 30, usize::MAX).len(), 20);
    }
}
