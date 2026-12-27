//! Jobs of the `vk-qsub` FIFO that pass other queues' (`submit_qsub::regroup_on`).

use ash::vk::Handle;

use super::*;
use crate::submit_qsub::{COALESCE_MAX, QsubQueue, run_regrouped};
use crate::testkit::Kit;

fn lane(queue: vk::Queue, family: u32) -> Lane {
    Lane {
        queue,
        gfx: false,
        tq: false,
        cq: false,
        rq: false,
        bq: false,
        family,
    }
}

fn job(lane: Lane, infos: Vec<QsubInfo>) -> QsubJob {
    QsubJob::Submit {
        lane,
        infos,
        what: "test",
        title: true,
    }
}

/// What may go ahead of what: never past the same queue, a signal it waits
/// for, a signal of the same semaphore, or a binary semaphore in use.
#[test]
fn vk_cpu_qsub_regroup_passes_by_the_semaphores() {
    let s = |h: u64, v: u64| sem(vk::Semaphore::from_raw(h), v);
    let on = |q: u64, waits: &[(u64, u64)], signals: &[(u64, u64)]| {
        let all = |l: &[(u64, u64)]| l.iter().map(|&(h, v)| s(h, v)).collect();
        // (The last info counts as the first does.)
        let empty = QsubInfo {
            waits: vec![],
            cbs: vec![],
            signals: vec![],
        };
        let info = QsubInfo {
            waits: all(waits),
            cbs: vec![],
            signals: all(signals),
        };
        job(lane(vk::Queue::from_raw(q), 0), vec![empty, info])
    };
    let graphics = on(1, &[(30, 4)], &[(10, 5)]);
    let passes = |j: &QsubJob| QsubJob::passes(j, &graphics);
    assert!(passes(&on(2, &[(30, 4)], &[(20, 7)])), "nothing of its");
    assert!(passes(&on(2, &[], &[(30, 5)])), "a timeline goes on");
    assert!(!passes(&on(1, &[], &[(20, 7)])), "the same queue");
    assert!(!passes(&on(2, &[(10, 5)], &[(20, 7)])), "waits for it");
    assert!(!passes(&on(2, &[], &[(10, 6)])), "its timeline");
    let flip = on(1, &[(40, 0)], &[(41, 0)]);
    assert!(!QsubJob::passes(&on(2, &[], &[(40, 0)]), &flip));
    assert!(!QsubJob::passes(&on(2, &[(41, 0)], &[]), &flip));
}

/// The three queues of a device with a timeline each, and what was submitted.
struct Rig<'a> {
    k: &'a Kit,
    queues: [(vk::Queue, u32); 3],
    tl: [Timeline; 3],
    pools: Vec<vk::CommandPool>,
    /// Empty command buffers, by queue, free to be pending many times.
    cb: [vk::CommandBuffer; 3],
}

impl Rig<'_> {
    fn new(k: &Kit) -> Rig<'_> {
        let q = &k.dev.queues;
        let queues = [
            (q.graphics, q.family),
            (q.compute, q.compute_family),
            (q.transfer, q.transfer_family),
        ];
        let d = &k.dev.device;
        let mut pools = Vec::new();
        let cb = queues.map(|(_, family)| {
            let ci = vk::CommandPoolCreateInfo::default().queue_family_index(family);
            // SAFETY: a pool and a buffer of ours, destroyed once idle.
            unsafe {
                let pool = d.create_command_pool(&ci, None).unwrap();
                pools.push(pool);
                let ai = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1);
                let cb = d.allocate_command_buffers(&ai).unwrap()[0];
                let bi = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
                d.begin_command_buffer(cb, &bi).unwrap();
                d.end_command_buffer(cb).unwrap();
                cb
            }
        });
        Rig {
            k,
            queues,
            tl: std::array::from_fn(|_| Timeline::new(&k.dev).unwrap()),
            pools,
            cb,
        }
    }

    /// `value` on queue `q` behind `waits`, `infos` infos of `cbs` buffers.
    fn job(
        &self,
        q: usize,
        value: u64,
        waits: &[(usize, u64)],
        infos: usize,
        cbs: usize,
    ) -> QsubJob {
        let infos = (0..infos)
            .map(|i| QsubInfo {
                waits: waits
                    .iter()
                    .filter(|w| i == 0 && w.1 > 0)
                    .map(|&(t, v)| sem(self.tl[t].semaphore, v))
                    .collect(),
                cbs: vec![vk::CommandBufferSubmitInfo::default().command_buffer(self.cb[q]); cbs],
                signals: (i + 1 == infos)
                    .then(|| sem(self.tl[q].semaphore, value))
                    .into_iter()
                    .collect(),
            })
            .collect();
        job(lane(self.queues[q].0, self.queues[q].1), infos)
    }

    /// `bursts` of jobs through a FIFO, `gap` apart as a submitter pushes them:
    /// the calls, the time in them, and the order the jobs' signals went out in.
    fn run(
        &self,
        bursts: Vec<Vec<QsubJob>>,
        gap: std::time::Duration,
        regroup: bool,
    ) -> (u64, std::time::Duration, Vec<(usize, u64)>) {
        let q = QsubQueue::new();
        let d = &self.k.dev.device;
        let (mut calls, mut took, mut order) = (0, std::time::Duration::ZERO, Vec::new());
        std::thread::scope(|s| {
            s.spawn(|| {
                for jobs in bursts {
                    let t = std::time::Instant::now();
                    for j in jobs {
                        q.push(j);
                    }
                    while t.elapsed() < gap {
                        std::hint::spin_loop();
                    }
                }
                q.stop();
            });
            run_regrouped(
                &q,
                COALESCE_MAX,
                QsubJob::joins,
                |a, b| regroup && QsubJob::passes(a, b),
                |run| {
                    let mut queue = vk::Queue::null();
                    let mut infos = Vec::new();
                    for j in &run {
                        let QsubJob::Submit { lane, infos: i, .. } = j else {
                            unreachable!()
                        };
                        assert!(queue == vk::Queue::null() || queue == lane.queue);
                        queue = lane.queue;
                        infos.extend(i.iter().map(QsubInfo::info));
                        for x in i.iter().flat_map(|i| &i.signals) {
                            let t = self.tl.iter().position(|t| t.semaphore == x.semaphore);
                            order.push((t.unwrap(), x.value));
                        }
                    }
                    let t = std::time::Instant::now();
                    // SAFETY: only this thread uses the queues (the tests that
                    // do are one process each); the buffers are ended and may
                    // be pending more than once.
                    let r = unsafe { d.queue_submit2(queue, &infos, vk::Fence::null()) };
                    took += t.elapsed();
                    calls += 1;
                    r.map_err(|e| e.to_string())
                },
            );
        });
        assert_eq!(q.take_failed(), None);
        (calls, took, order)
    }

    /// Whether the timelines reach `values`.
    fn reach(&self, values: [u64; 3]) -> bool {
        (0..3).all(|t| {
            self.tl[t]
                .wait(&self.k.dev, values[t], 10_000_000_000)
                .unwrap()
        })
    }

    fn end(self) {
        // SAFETY: every submission has completed (`reach`).
        unsafe {
            self.k.dev.device.device_wait_idle().unwrap();
            for p in self.pools {
                self.k.dev.device.destroy_command_pool(p, None);
            }
        }
        for t in self.tl {
            t.destroy(&self.k.dev);
        }
        self.k.vvl_check().unwrap();
    }
}

/// Random work of three queues that waits for each other's: all of it runs, no
/// wait goes to Vulkan ahead of its signal and every timeline keeps its order.
#[test]
fn vk_gpu_qsub_regroup_every_wait_follows_its_signal() {
    let Some(k) = Kit::for_test() else { return };
    let r = Rig::new(k);
    if r.queues[0].0 == r.queues[1].0 || r.queues[0].0 == r.queues[2].0 {
        return r.end();
    }
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut below = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut at = [0u64; 3];
    let (mut joined, mut jobs_all) = (0, 0);
    for gap in [0, 0, 20, 60] {
        let mut needs = std::collections::HashMap::new();
        let jobs: Vec<_> = (0..400)
            .map(|_| {
                let q = below(3) as usize;
                let mut waits = Vec::new();
                for t in (0..3).filter(|&t| t != q) {
                    if below(3) == 0 {
                        waits.push((t, at[t] - below(3).min(at[t])));
                    }
                }
                at[q] += 1;
                needs.insert((q, at[q]), waits.clone());
                vec![r.job(q, at[q], &waits, 1 + below(3) as usize, 2)]
            })
            .collect();
        let before: Vec<u64> = (0..3)
            .map(|t| at[t] - needs.keys().filter(|k| k.0 == t).count() as u64)
            .collect();
        let gap = std::time::Duration::from_micros(gap);
        let (calls, _, order) = r.run(jobs, gap, true);
        let mut out = [before[0], before[1], before[2]];
        for (t, v) in order {
            assert_eq!(v, out[t] + 1, "timeline {t} in order");
            for &(w, need) in &needs[&(t, v)] {
                assert!(out[w] >= need, "({t}, {v}) waits for ({w}, {need})");
            }
            out[t] = v;
        }
        assert_eq!(out, at);
        assert!(r.reach(at));
        joined += 400 - calls;
        jobs_all += 400;
    }
    assert!(joined > 0, "none of {jobs_all} jobs joined another's call");
    r.end();
}

/// Bursts of releases (the ring's DMA, a graphics batch behind it, compute), a
/// millisecond apart, as a pump pushes them: the calls and the driver's time in
/// them, without and with regrouping, the least of ten turns each (other work on
/// the PC only adds). Prints; asserts nothing about time.
#[test]
#[ignore]
fn vk_gpu_p99_bench_qsub_regroup() {
    let Some(k) = Kit::for_test() else { return };
    let r = Rig::new(k);
    let mut at = [0u64; 3];
    const BURSTS: u64 = 100;
    for releases in [1, 2, 3, 5] {
        let mut least = [(u64::MAX, f64::MAX); 2];
        for turn in 0..20 {
            let regroup = turn % 2 == 1;
            let mut jobs = Vec::new();
            for _ in 0..BURSTS {
                let mut burst = Vec::new();
                for _ in 0..releases {
                    let g = at[0];
                    at.iter_mut().for_each(|v| *v += 1);
                    burst.push(r.job(2, at[2], &[(2, at[2] - 1)], 1, 1));
                    burst.push(r.job(0, at[0], &[(2, at[2])], 3, 20));
                    burst.push(r.job(1, at[1], &[(2, at[2]), (0, g)], 2, 8));
                }
                jobs.push(burst);
            }
            let gap = std::time::Duration::from_millis(1);
            let (calls, took, _) = r.run(jobs, gap, regroup);
            assert!(r.reach(at));
            let best = &mut least[usize::from(regroup)];
            best.0 = best.0.min(calls);
            best.1 = best.1.min(took.as_secs_f64() * 1e6 / BURSTS as f64);
        }
        eprintln!(
            "{releases} releases at once: {:.1} calls and {:.0} us a burst, regrouped {:.1} and {:.0}",
            least[0].0 as f64 / BURSTS as f64,
            least[0].1,
            least[1].0 as f64 / BURSTS as f64,
            least[1].1
        );
    }
    r.end();
}
