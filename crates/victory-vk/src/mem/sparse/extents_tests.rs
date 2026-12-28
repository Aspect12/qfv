use super::*;

fn ext(block: u32, start: u32, len: u32) -> Extent {
    Extent { block, start, len }
}

#[test]
fn vk_cpu_the_longest_stretches_go_first_and_the_rest_fits_tightly() {
    let desc = |r: &[(u32, u32)]| -> Vec<u32> {
        let mut v: Vec<u32> = r.iter().flat_map(|r| r.0..r.1).collect();
        v.sort_unstable_by_key(|&p| Reverse(p));
        v
    };
    let free = vec![
        desc(&[(0, 64)]),
        desc(&[(3, 4), (10, 30), (40, 45)]),
        Vec::new(),
        desc(&[(7, 27)]),
    ];
    // 64 of a whole block, then 20 of the busier of two that fit.
    assert_eq!(plan(&free, 84), [ext(0, 0, 64), ext(3, 7, 20)]);
    assert_eq!(plan(&free, 67), [ext(0, 0, 64), ext(1, 40, 3)]);
    // More than there is: all of it.
    let all = plan(&free, 1000);
    assert_eq!(all.iter().map(|e| e.len).sum::<u32>(), 110);
    let mut left = free.clone();
    take(&mut left, &plan(&free, 67));
    assert_eq!(
        left,
        [
            Vec::new(),
            desc(&[(3, 4), (10, 30), (43, 45)]),
            Vec::new(),
            desc(&[(7, 27)])
        ]
    );
    let rest = plan(&left, 1000);
    take(&mut left, &rest);
    assert!(left.iter().all(Vec::is_empty));
}

/// A pool under churn: bursts of new pages among small ones, and the reclaim
/// taking most of the oldest ones.
struct Churn {
    free: Vec<Vec<u32>>,
    live: std::collections::VecDeque<Vec<(u32, u32)>>,
    rng: u64,
    extents: bool,
    most: usize,
    keep: Keep,
}

/// What the reclaim leaves: one piece of `piece` pages in `of`.
#[derive(Clone, Copy, Debug)]
struct Keep {
    piece: usize,
    of: u64,
}

const BLOCK: u32 = 64;

impl Churn {
    fn rand(&mut self, n: u64) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng % n
    }

    fn free_pages(&self) -> usize {
        self.free.iter().map(Vec::len).sum()
    }

    /// Backs `n` pages; how many runs they are.
    fn back(&mut self, n: usize) -> usize {
        while self.free_pages() < n {
            self.free.push((0..BLOCK).rev().collect());
        }
        self.most = self.most.max(self.free.len());
        let mut got: Vec<(u32, u32)> = Vec::new();
        if self.extents && n >= MIN {
            let p = plan(&self.free, n);
            take(&mut self.free, &p);
            for e in p {
                got.extend((e.start..e.start + e.len).map(|i| (e.block, i)));
            }
        } else {
            while got.len() < n {
                let b = (0..self.free.len())
                    .filter(|&b| !self.free[b].is_empty())
                    .min_by_key(|&b| self.free[b].len())
                    .unwrap();
                while got.len() < n
                    && let Some(i) = self.free[b].pop()
                {
                    got.push((b as u32, i));
                }
            }
        }
        assert_eq!(got.len(), n);
        let runs = 1 + got
            .windows(2)
            .filter(|w| (w[0].0, w[0].1 + 1) != w[1])
            .count();
        self.live.push_back(got);
        runs
    }

    /// The reclaim: most of the oldest pages, until `want` are free.
    fn reclaim(&mut self, want: usize) {
        while self.free_pages() < want {
            let old = self.live.pop_front().unwrap();
            let mut kept = Vec::new();
            let mut stays = false;
            for (i, p) in old.into_iter().enumerate() {
                if i % self.keep.piece == 0 {
                    stays = self.rand(self.keep.of) == 0;
                }
                if stays {
                    kept.push(p);
                    continue;
                }
                let v = &mut self.free[p.0 as usize];
                let at = v.partition_point(|&q| q > p.1);
                v.insert(at, p.1);
            }
            if !kept.is_empty() {
                self.live.push_back(kept);
            }
        }
    }
}

/// `[runs of the bursts, their pages, most blocks]`.
fn churn(extents: bool, keep: Keep) -> [usize; 3] {
    let mut c = Churn {
        free: Vec::new(),
        live: Default::default(),
        rng: 0x9E37_79B9_7F4A_7C15,
        extents,
        most: 0,
        keep,
    };
    let (mut runs, mut pages) = (0, 0);
    // 1 GB in use, then as much again some ten times over.
    for i in 0..1200 {
        let burst = i % 16 == 0;
        let n = if burst {
            1500 + c.rand(1000)
        } else {
            1 + c.rand(24)
        } as usize;
        let r = c.back(n);
        if burst && i > 400 {
            runs += r;
            pages += n;
        }
        let used = c.free.len() * BLOCK as usize - c.free_pages();
        if used > 16_000 {
            c.reclaim(4096);
        }
    }
    [runs, pages, c.most]
}

/// How much it saves hangs on what the reclaim leaves behind: pages that go cold
/// together leave long stretches, survivors strewn about leave none to find.
#[test]
fn vk_cpu_w15c_bursts_make_fewer_runs_in_a_worn_pool_of_the_same_size() {
    let gone = Keep {
        piece: 1,
        of: 1 << 40,
    };
    // (With no survivors there is little to save: no more runs than before.)
    for (keep, most) in [
        (Keep { piece: 1, of: 4 }, 80),
        (Keep { piece: 8, of: 8 }, 80),
        (Keep { piece: 32, of: 8 }, 80),
        (gone, 100),
    ] {
        let (old, new) = (churn(false, keep), churn(true, keep));
        eprintln!(
            "{keep:?}: pages a run {:.1}, with extents {:.1}; most blocks {} and {}",
            old[1] as f64 / old[0] as f64,
            new[1] as f64 / new[0] as f64,
            old[2],
            new[2]
        );
        assert_eq!(old[1], new[1]);
        assert!(new[0] * 100 <= old[0] * most, "{keep:?}: {old:?} {new:?}");
        assert!(new[2] <= old[2], "no more memory: {old:?} {new:?}");
    }
}
