use std::sync::Barrier;

use super::super::super::cache::{Asking, Key, recorder_fs_reads};
use super::super::super::keep::set_origin;
use super::super::super::test_shaders::{POOL_ADD, TRI_FRAG, TRI_VERT};
use super::super::tests::{World, key, root, spirv, world};
use super::*;
use crate::shader::layout::RootViewKind;
use crate::testkit::Kit;

/// Reads of the counter are of the whole process: one test at a time.
static COUNTED: Mutex<()> = Mutex::new(());

/// `words` in `cache` under a key of their own, held by no one.
fn cold_stage(cache: &Arc<Cache>, n: u8, words: &[u32]) -> (Kept, std::sync::Weak<Spirv>) {
    let s = spirv(words, 0);
    let k = Key([n; 32]);
    cache.put(&k, &s).unwrap();
    set_origin(&s, cache, k);
    let kept = Kept::new(s.clone());
    assert!(kept.let_go());
    let weak = Arc::downgrade(&s);
    drop(s);
    assert!(weak.upgrade().is_none());
    (kept, weak)
}

fn rest() -> ColdRest {
    ColdRest::Compute(CsRest {
        ticket: 3,
        push: Default::default(),
        push_bytes: 0,
        layout: vk::PipelineLayout::null(),
    })
}

fn cache(tag: &str) -> (Arc<Cache>, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("vk-words-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    (Arc::new(Cache::open(&dir).unwrap()), dir)
}

#[test]
fn vk_cpu_a_recording_that_asks_reads_no_file() {
    let _one = lock(&COUNTED);
    let (cache, dir) = cache("ask");
    let (kept, _) = cold_stage(&cache, 0xa1, &[7; 64]);
    let before = recorder_fs_reads();
    let asking = Asking::begin();
    let cold = Cold::new(
        false,
        rest(),
        vec![
            (Stage::Vertex, Source::Kept(kept.clone())),
            (Stage::Pixel, Source::Held(spirv(&[9; 8], 0))),
        ],
    );
    assert_eq!(cold.missing(), [0], "only what is not held is to be read");
    assert_eq!(recorder_fs_reads(), before);
    // The reader's part, on a thread that asks for nothing.
    std::thread::scope(|s| {
        s.spawn(|| assert!(cold.read(0), "the last one"));
    });
    assert_eq!(recorder_fs_reads(), before);
    assert_eq!(
        cold.programs[0]
            .words
            .get()
            .unwrap()
            .as_ref()
            .unwrap()
            .words,
        [7; 64]
    );
    // Held now: the next pipeline of it has nothing to read.
    assert!(
        Cold::new(
            false,
            rest(),
            vec![(Stage::Vertex, Source::Kept(kept.clone()))]
        )
        .missing()
        .is_empty()
    );
    // The count does count: a read on this thread, as before the readers.
    assert!(kept.let_go());
    drop(cold);
    assert!(kept.get().is_ok());
    assert_eq!(recorder_fs_reads(), before + 1);
    drop(asking);
    assert!(kept.let_go());
    assert!(kept.get().is_ok());
    assert_eq!(recorder_fs_reads(), before + 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vk_cpu_words_read_for_a_job_are_not_held_after_it() {
    let (cache, dir) = cache("ram");
    let (kept, _) = cold_stage(&cache, 0xa2, &[5; 64]);
    let cold = Cold::new(
        false,
        rest(),
        vec![(Stage::Compute, Source::Kept(kept.clone()))],
    );
    assert!(cold.read(0));
    let Ok(Job::Compute(job)) = cold.job() else {
        panic!("no job");
    };
    let weak = Arc::downgrade(&job.spirv);
    drop((cold, job));
    // The one holder left is `Kept`, which `cool` empties.
    assert!(weak.upgrade().is_some());
    assert!(kept.let_go());
    assert!(weak.upgrade().is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vk_cpu_an_entry_that_is_gone_fails_its_job() {
    let (cache, dir) = cache("gone");
    let (kept, _) = cold_stage(&cache, 0xa3, &[5; 64]);
    let _ = std::fs::remove_dir_all(&dir);
    let cold = Cold::new(false, rest(), vec![(Stage::Compute, Source::Kept(kept))]);
    assert!(cold.read(0));
    assert!(cold.job().is_err());
    // As does one whose making panics.
    let bad = Source::Made(Box::new(|| panic!("on purpose")));
    let cold = Cold::new(false, rest(), vec![(Stage::Compute, bad)]);
    assert!(cold.read(0));
    assert!(cold.job().is_err());
}

fn ask(pool: &CompilePool, k: &GraphicsKey, vs: Source, ps: Source) -> Ticket {
    let _asking = Asking::begin();
    let programs = vec![
        (Stage::Vertex, vs, root(2, vec![], 0)),
        (Stage::Pixel, ps, root(4, vec![], 16)),
    ];
    pool.graphics_from(k, programs, None)
}

#[test]
fn vk_gpu_a_first_bind_is_read_by_the_readers_all_at_once() {
    let Some(k) = Kit::for_test() else { return };
    let _one = lock(&COUNTED);
    let dev = &k.dev;
    let w: World = world(dev, "words");
    let pool = CompilePool::new(dev, w.layouts.clone(), w.cache.clone(), 1).unwrap();
    let before = recorder_fs_reads();
    let (vs, vs_words) = cold_stage(&w.cache, 0xb1, TRI_VERT);
    let (ps, ps_words) = cold_stage(&w.cache, 0xb2, TRI_FRAG);
    let t = ask(
        &pool,
        &key(true),
        Source::Kept(vs.clone()),
        Source::Kept(ps.clone()),
    );
    let made = pool.wait(t).unwrap();
    assert_eq!(made.push[Stage::Pixel as usize].base, 16);
    assert_eq!(recorder_fs_reads(), before, "no file read by who asked");
    assert!(vs_words.upgrade().is_none() && ps_words.upgrade().is_none());

    // Two programs' words come at once: each is got only while the other is.
    let both = Arc::new(Barrier::new(2));
    let slow = |words: &'static [u32]| {
        let both = both.clone();
        Source::Made(Box::new(move || {
            both.wait();
            std::thread::sleep(Duration::from_millis(100));
            Ok(spirv(words, 0))
        }))
    };
    let t = ask(&pool, &key(false), slow(TRI_VERT), slow(TRI_FRAG));
    // The one wait of 1 ms begins when the words are there, and what was
    // spent on them is not taken from it.
    let left = pool.wait_left(t, Duration::from_millis(1)).unwrap();
    assert!(left >= Duration::from_millis(50), "{left:?}");
    assert!(pool.wait(t).is_ok());

    // A program that cannot be made refuses the pipeline, in its words.
    let mut other = key(true);
    other.color_formats.truncate(1);
    other.blend.truncate(1);
    let none = Source::Made(Box::new(|| Err(Error::Other("no such stage".into()))));
    let t = ask(&pool, &other, Source::Kept(vs), none);
    assert_eq!(pool.wait(t).unwrap_err().to_string(), "no such stage");

    // Evicted and its words let go: made again, with no read by who asks.
    let cs = spirv(POOL_ADD, 0);
    w.cache.put(&Key([0xb3; 32]), &cs).unwrap();
    set_origin(&cs, &w.cache, Key([0xb3; 32]));
    let t = pool.compute(cs, root(2, vec![(0, RootViewKind::Uav)], 0));
    let first = pool.wait(t).unwrap();
    {
        let slot = pool.shared.slot(t.0).unwrap();
        let Some(RecreateSpec::Compute { spirv, .. }) = slot.recreate.get() else {
            panic!("not to be made again");
        };
        let old = slot.made.take().unwrap();
        slot.made.evicted.store(true, Ordering::Release);
        // SAFETY: nothing was recorded with it.
        unsafe { dev.device.destroy_pipeline(old, None) };
        assert!(spirv.let_go());
        assert!(spirv.held().is_none());
    }
    assert!(pool.get(t).is_none(), "asked for, not there yet");
    let again = pool.wait(t).unwrap();
    assert_eq!((again.layout, again.push), (first.layout, first.push));
    assert_eq!(recorder_fs_reads(), before);
    let start = Instant::now();
    while pool.busy() > 0 {
        assert!(start.elapsed().as_secs() < 60);
        std::thread::sleep(Duration::from_millis(5));
    }
    k.vvl_check().unwrap();
    pool.destroy(dev);
    w.end(dev);
    k.vvl_check().unwrap();
}
