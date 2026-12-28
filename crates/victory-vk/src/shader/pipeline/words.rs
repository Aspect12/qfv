//! The words of a pipeline's programs, got by threads that do nothing else
//! (`VICTORY_VK_PIPE_ASYNC_READ`, `super::super::keep`).
//!
//! A recording that asks for a pipeline hands over where its programs' words
//! are ([`Source`]). Those held in memory are taken on the spot; for the rest
//! each program is a [`Read`] of its own, so a pipeline waits for its slowest
//! file and not for the sum of them. The thread that gets the last one queues
//! the compile, as one a recording waits for.
//!
//! The readers are not the compile workers: with every worker on a pipeline
//! of a second, a read of a millisecond would wait behind them, which it did
//! not when the recording read for itself.
//!
//! The recording still waits for the pipeline as before
//! ([`Shared::wait_for_words`], then `CompilePool::wait_left`'s limit), so
//! the same draws are made.

use super::*;

/// Threads that read: two recordings' vertex and pixel programs at once.
pub(super) const READERS: usize = 4;

/// Pauses between tries at an entry that does not open. (The recording that
/// read for itself tried again at each draw; a ticket's failure is for good.)
const PAUSES: [Duration; 3] = [
    Duration::from_millis(1),
    Duration::from_millis(10),
    Duration::from_millis(50),
];

/// The longest a recording waits for words before its wait for the pipeline
/// begins anyway.
const LONGEST: Duration = Duration::from_secs(1);

/// Recordings' waits for words, and their time in ns.
pub(in super::super) static WORD_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Where a program's words are.
pub enum Source {
    Held(Arc<Spirv>),
    /// Perhaps let go, to be read from the translation cache again.
    Kept(Kept),
    /// Made by this, on a reader.
    Made(Box<dyn FnOnce() -> Result<Arc<Spirv>> + Send>),
}

/// What a job is made of besides its words.
pub(super) enum ColdRest {
    Compute(CsRest),
    Graphics(Box<GfxRest>),
}

/// One program: its words once they are there, else who gets them.
struct Program {
    stage: Stage,
    words: OnceLock<Result<Arc<Spirv>>>,
    from: Mutex<Option<Source>>,
}

/// A job whose words are being gathered.
pub(super) struct Cold {
    /// An evicted pipeline's: a failure leaves it evicted, for a later ask.
    again: bool,
    rest: ColdRest,
    programs: Vec<Program>,
    /// Programs without words yet.
    left: AtomicUsize,
}

impl Cold {
    /// Takes the words that are held; reads nothing.
    pub(super) fn new(again: bool, rest: ColdRest, programs: Vec<(Stage, Source)>) -> Cold {
        let mut left = 0;
        let programs = programs
            .into_iter()
            .map(|(stage, source)| {
                let held = match &source {
                    Source::Held(s) => Some(s.clone()),
                    Source::Kept(k) => k.ready(),
                    Source::Made(_) => None,
                };
                left += usize::from(held.is_none());
                Program {
                    stage,
                    from: Mutex::new(held.is_none().then_some(source)),
                    words: held.map_or_else(OnceLock::new, |s| OnceLock::from(Ok(s))),
                }
            })
            .collect();
        Cold {
            again,
            rest,
            programs,
            left: AtomicUsize::new(left),
        }
    }

    fn ticket(&self) -> u64 {
        match &self.rest {
            ColdRest::Compute(r) => r.ticket,
            ColdRest::Graphics(r) => r.ticket,
        }
    }

    /// The programs without words.
    fn missing(&self) -> Vec<usize> {
        let missing = |p: &Program| p.words.get().is_none();
        (0..self.programs.len())
            .filter(|&i| missing(&self.programs[i]))
            .collect()
    }

    /// Gets the words of program `i`; whether they were the last.
    fn read(&self, i: usize) -> bool {
        let p = &self.programs[i];
        let Some(from) = lock(&p.from).take() else {
            return false;
        };
        // A panic is this program's failure: whoever waits must hear of it.
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match from {
            Source::Held(s) => Ok(s),
            Source::Kept(k) => k.get_within(&PAUSES),
            Source::Made(make) => make(),
        }))
        .unwrap_or_else(|_| Err(Error::Other("a program's making panicked".into())));
        let _ = p.words.set(got);
        self.left.fetch_sub(1, Ordering::AcqRel) == 1
    }

    /// The job, once no program lacks its words.
    fn job(&self) -> Result<Job> {
        let words = |p: &Program| match p.words.get() {
            Some(r) => r.clone(),
            None => Err(Error::Unsupported("a program with no words")),
        };
        Ok(match &self.rest {
            ColdRest::Compute(r) => Job::Compute(CsJob {
                ticket: r.ticket,
                spirv: words(&self.programs[0])?,
                push: r.push,
                push_bytes: r.push_bytes,
                layout: r.layout,
            }),
            ColdRest::Graphics(r) => Job::Graphics(GfxJob {
                ticket: r.ticket,
                key: r.key.clone(),
                programs: self
                    .programs
                    .iter()
                    .map(|p| Ok((p.stage, words(p)?)))
                    .collect::<Result<_>>()?,
                push: r.push,
                push_bytes: r.push_bytes,
                layout: r.layout,
            }),
        })
    }
}

/// One program for a reader to get.
pub(super) struct Read {
    cold: Arc<Cold>,
    program: usize,
}

impl Read {
    pub(super) fn ticket(&self) -> u64 {
        self.cold.ticket()
    }
}

impl Shared {
    /// Queues the job of `cold`: at once if its words are held, else after
    /// the readers have got them.
    pub(super) fn gather(&self, cold: Cold) {
        let missing = cold.missing();
        if missing.is_empty() {
            return self.gathered(&cold, false);
        }
        if !super::super::keep::async_read() {
            // No readers: here, as before them.
            for i in missing {
                cold.read(i);
            }
            return self.gathered(&cold, false);
        }
        let cold = Arc::new(cold);
        let mut q = lock(&self.queues);
        if q.shutdown {
            return;
        }
        if let Some(slot) = self.slot(cold.ticket()) {
            slot.reading.store(true, Ordering::Release);
        }
        for &program in &missing {
            let cold = cold.clone();
            q.read.push_back(Read { cold, program });
        }
        drop(q);
        for _ in missing {
            self.read_work.notify_one();
        }
    }

    /// `cold` has its words, or the reason it has not.
    fn gathered(&self, cold: &Cold, read: bool) {
        let id = cold.ticket();
        match cold.job() {
            // A recording waits for what had to be read, or made again.
            Ok(job) if read || cold.again => self.enqueue_urgent(job),
            Ok(job) => self.enqueue(job),
            Err(_) if cold.again => {
                if let Some(slot) = self.slot(id) {
                    slot.recreating.store(false, Ordering::Release);
                }
            }
            Err(e) => self.publish(id, Err(e)),
        }
        if read {
            if let Some(slot) = self.slot(id) {
                slot.reading.store(false, Ordering::Release);
            }
            self.wake();
        }
    }

    /// Waits until the words of `slot`'s programs are read, if they are being
    /// read; how long that was.
    pub(super) fn wait_for_words(&self, slot: &Slot<'_>) -> Duration {
        if !slot.reading.load(Ordering::Acquire) {
            return Duration::ZERO;
        }
        let began = Instant::now();
        let mut g = lock(&self.done);
        while slot.reading.load(Ordering::Acquire) {
            let Some(left) = LONGEST.checked_sub(began.elapsed()) else {
                break;
            };
            g = self
                .done_cv
                .wait_timeout(g, left)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        drop(g);
        let waited = began.elapsed();
        WORD_WAITS[0].fetch_add(1, Ordering::Relaxed);
        WORD_WAITS[1].fetch_add(waited.as_nanos() as u64, Ordering::Relaxed);
        waited
    }

    fn next_read(&self) -> Option<Read> {
        let mut q = lock(&self.queues);
        loop {
            if q.shutdown {
                return None;
            }
            if let Some(r) = q.read.pop_front() {
                // (Under the lock: `busy` never sees it in neither place.)
                RUNNING.fetch_add(1, Ordering::Relaxed);
                return Some(r);
            }
            q = self.read_work.wait(q).unwrap_or_else(|p| p.into_inner());
        }
    }
}

/// A reader's life.
pub(super) fn reader(sh: &Shared) {
    while let Some(Read { cold, program }) = sh.next_read() {
        if cold.read(program) {
            sh.gathered(&cold, true);
        }
        RUNNING.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests;
