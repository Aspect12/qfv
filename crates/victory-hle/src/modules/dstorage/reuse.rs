//! How soon the title reads the same bytes of a file again: whether a cache
//! of decoded requests would pay. Always on, a lookup a file read, and one line
//! every 10 s (`dstorage: reuse`). It keeps no bytes, only when each request
//! was last seen.
//!
//! **Why a figure and not a cache.** A cache of 128 or 256 MiB holds what the
//! title read in the last one or two seconds of a fast drive (~170 MB/s), and
//! it costs a copy of every request that is not in it, and its memory, which
//! the PC may not have. It saves the inflate of those that are. Which of the
//! two is more is the share of requests that come again within that many
//! bytes: this line. The requests are counted by their decoded bytes since the
//! last read of the same source, so `le_128mb` is what an LRU cache of 128 MiB
//! would have found (or a little less: bytes read twice in between count
//! twice).

use std::collections::HashMap;
use std::sync::Mutex;

/// Upper edges of the buckets, in MiB of requests in between.
const EDGES_MB: [u64; 4] = [128, 256, 1024, 4096];
/// Requests remembered at most (a few MB); past it, those last seen longest
/// ago go, down to half.
const MOST: usize = 1 << 16;

/// A request's source: file object, offset, compressed bytes.
type Key = (usize, u64, u32);

#[derive(Default)]
struct Seen {
    /// Decoded bytes of all requests so far, at each source's last read.
    last: HashMap<Key, u64>,
    bytes: u64,
    /// Since the last line: requests and their bytes, all and by bucket.
    all: [u64; 2],
    again: [[u64; 2]; EDGES_MB.len()],
}

static SEEN: Mutex<Option<Seen>> = Mutex::new(None);

impl Seen {
    fn note(&mut self, key: Key, bytes: u64) {
        let before = self.last.insert(key, self.bytes);
        if let Some(before) = before {
            let between = (self.bytes - before) >> 20;
            if let Some(i) = EDGES_MB.iter().position(|&e| between < e) {
                self.again[i][0] += 1;
                self.again[i][1] += bytes;
            }
        }
        self.all[0] += 1;
        self.all[1] += bytes;
        self.bytes += bytes;
        if self.last.len() > MOST {
            let mut at: Vec<u64> = self.last.values().copied().collect();
            let (_, &mut middle, _) = at.select_nth_unstable(MOST / 2);
            self.last.retain(|_, a| *a > middle);
        }
    }

    fn line(&mut self) -> String {
        let all = std::mem::take(&mut self.all);
        let again = std::mem::take(&mut self.again);
        let mut out = format!(
            "dstorage: reuse (10 s): reqs={} mb={:.0}",
            all[0],
            all[1] as f64 / 1e6
        );
        let mut sum = [0u64; 2];
        for (edge, [n, bytes]) in EDGES_MB.iter().zip(again) {
            sum = [sum[0] + n, sum[1] + bytes];
            out += &format!(
                " le_{edge}mb={} ({:.1}% of the bytes)",
                sum[0],
                100.0 * sum[1] as f64 / all[1].max(1) as f64
            );
        }
        out
    }
}

/// `file`'s `size` bytes at `offset` were read and made `bytes`.
pub(super) fn note(file: usize, offset: u64, size: u32, bytes: u64) {
    SEEN.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .note((file, offset, size), bytes);
}

/// The line's figures since the last one.
pub(super) fn line() -> String {
    SEEN.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_default()
        .line()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn a_second_read_counts_by_the_bytes_in_between() {
        let mut s = Seen::default();
        s.note((1, 0, 10), 100 * MB); // the first
        s.note((1, 0, 10), 100 * MB); // 100 MB after it
        s.note((1, 0, 11), 100 * MB); // another length
        s.note((2, 0, 10), 100 * MB); // another file
        s.note((1, 0, 10), 100 * MB); // 300 MB after its last
        assert_eq!(s.again.map(|b| b[0]), [1, 0, 1, 0]);
        let line = s.line();
        assert!(line.contains("reqs=5 "), "{line}");
        assert!(line.contains("le_128mb=1 (20.0% of the bytes)"), "{line}");
        assert!(line.contains("le_1024mb=2 (40.0%"), "{line}");
        assert!(s.line().contains("reqs=0 "), "the figures start again");
    }

    #[test]
    fn it_remembers_a_bounded_number_the_latest() {
        let mut s = Seen::default();
        for k in 0..3 * MOST as u64 {
            s.note((1, k, 1), 1);
            assert!(s.last.len() <= MOST);
        }
        assert!(s.last.contains_key(&(1, 3 * MOST as u64 - 1, 1)));
        assert!(!s.last.contains_key(&(1, 0, 1)));
    }
}
