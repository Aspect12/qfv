//! What a bind takes to land, by its runs: the 10 s line's `land_by_runs=`.
//!
//! `bind_land=` tells binds apart by what they do. This one is there to say
//! whether the time goes with the runs or with the pages, and how much of it is
//! the queue: only binds that wait for no reader and find no other bind on its
//! way are sorted by size, the rest are `behind=` and `waits=`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

/// The upper ends of the classes of runs (the last has none).
const ENDS: [usize; 5] = [16, 64, 256, 1024, usize::MAX];
const BEHIND: usize = ENDS.len();
const WAITS: usize = BEHIND + 1;

struct Sent {
    value: u64,
    at: Instant,
    class: usize,
    runs: u64,
    pages: u64,
    rows: u64,
}

static SENT: Mutex<VecDeque<Sent>> = Mutex::new(VecDeque::new());
/// Per class: `[binds, ns, the longest, runs, pages, rows]`.
static STATS: [[AtomicU64; 6]; WAITS + 1] = [const { [const { AtomicU64::new(0) }; 6] }; WAITS + 1];

/// The driver has the bind that signals `value`: `runs` runs of `pages` pages in
/// `rows` rows of addresses, which is as few runs as any backing could make.
pub(super) fn sent(value: u64, runs: usize, pages: u64, rows: u64, waits: bool) {
    let mut s = SENT.lock().unwrap_or_else(PoisonError::into_inner);
    if s.len() >= 1024 {
        // Nothing asks what has landed (tests).
        s.clear();
    }
    let class = if waits {
        WAITS
    } else if !s.is_empty() {
        BEHIND
    } else {
        ENDS.iter().position(|&e| runs <= e).unwrap_or(BEHIND - 1)
    };
    s.push_back(Sent {
        value,
        at: Instant::now(),
        class,
        runs: runs as u64,
        pages,
        rows,
    });
}

/// The bind timeline has reached `done`.
pub(crate) fn landed(done: u64) {
    let mut s = SENT.lock().unwrap_or_else(PoisonError::into_inner);
    while s.front().is_some_and(|b| b.value <= done) {
        let b = s.pop_front().expect("front was Some");
        let ns = b.at.elapsed().as_nanos() as u64;
        let c = &STATS[b.class];
        c[0].fetch_add(1, Relaxed);
        c[1].fetch_add(ns, Relaxed);
        c[2].fetch_max(ns, Relaxed);
        c[3].fetch_add(b.runs, Relaxed);
        c[4].fetch_add(b.pages, Relaxed);
        c[5].fetch_add(b.rows, Relaxed);
    }
}

/// `<class>:<binds>/<mean ms>/<max ms>/<mean runs>/<mean pages>/<mean
/// rows>` of each class
/// with any since the last call.
pub(super) fn take_report() -> String {
    let mut out = Vec::new();
    for (i, c) in STATS.iter().enumerate() {
        let v: [u64; 6] = std::array::from_fn(|k| c[k].swap(0, Relaxed));
        if v[0] == 0 {
            continue;
        }
        let name = match i {
            BEHIND => "behind".to_string(),
            WAITS => "waits".to_string(),
            i if ENDS[i] == usize::MAX => format!(">{}", ENDS[i - 1]),
            i => format!("<={}", ENDS[i]),
        };
        out.push(format!(
            "{name}:{}/{:.2}/{:.1}/{}/{}/{}",
            v[0],
            v[1] as f64 / v[0] as f64 / 1e6,
            v[2] as f64 / 1e6,
            v[3] / v[0],
            v[4] / v[0],
            v[5] / v[0],
        ));
    }
    out.join(" ")
}
