//! Which spans reach into each of many intervals, in one walk over both.
//!
//! The dump asked every span for every gap. Run 2900 had 68,767 gaps: it held
//! the submitter's lock for 6.5 s, past the hang watchdog.

/// Spans by start, and those under way at the last interval asked for.
pub(super) struct Sweep<'a, T> {
    spans: Vec<&'a T>,
    ends: fn(&T) -> (u64, u64),
    next: usize,
    open: Vec<&'a T>,
}

impl<'a, T> Sweep<'a, T> {
    /// `ends`: a span's start and end.
    pub(super) fn new(
        spans: impl Iterator<Item = &'a T>,
        ends: fn(&T) -> (u64, u64),
    ) -> Sweep<'a, T> {
        let mut spans: Vec<&T> = spans.collect();
        spans.sort_by_key(|s| ends(s).0);
        Sweep {
            spans,
            ends,
            next: 0,
            open: Vec::new(),
        }
    }

    /// The spans that reach into `[a, b)`, by start. Ask in order: no interval
    /// begins before the last one's end.
    pub(super) fn over(&mut self, a: u64, b: u64) -> &[&'a T] {
        let ends = self.ends;
        self.open.retain(|s| ends(s).1 > a);
        while let Some(s) = self.spans.get(self.next).filter(|s| ends(s).0 < b) {
            if ends(s).1 > a {
                self.open.push(s);
            }
            self.next += 1;
        }
        &self.open
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The walk finds what a look at every span finds, long spans over many
    /// intervals included.
    #[test]
    fn vk_cpu_p99_a_sweep_finds_what_a_scan_does() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rng = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let spans: Vec<(u64, u64)> = (0..500)
            .map(|k| {
                let at = rng(10_000);
                (at, at + rng(if k % 20 == 0 { 3000 } else { 30 }))
            })
            .collect();
        let mut s = Sweep::new(spans.iter(), |s| *s);
        let (mut at, mut found) = (0, 0);
        while at < 10_000 {
            let (a, b) = (at + rng(20), at + 20 + rng(40));
            let mut want: Vec<_> = (spans.iter()).filter(|s| s.0 < b && s.1 > a).collect();
            want.sort_by_key(|s| s.0);
            assert_eq!(s.over(a, b), want, "{a}..{b}");
            found += want.len();
            at = b;
        }
        assert!(found > 500);
    }
}
