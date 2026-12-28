//! The form of a graphics pipeline that leaves pixels of each quad out, for the title's fades
//! between levels of detail (`victory_vk::shader::quad_fade`).
//!
//! A fade lasts a few frames and can begin at any draw, so nothing waits for this form. The first
//! draw that wants it asks for it ([`faded`]); a thread of its own reads the stages' SPIR-V, makes
//! the pixel program's other form and hands the pipeline to the compile pool. Until it is there the
//! draw is made whole, as every one was before.
//!
//! The pixel program of such a form is another one to the driver than the PSO's own, so neither
//! the PSO's pipeline nor its libraries in the driver's cache serve it. A run records the forms it
//! asks for (`f` records, `crate::pipeline::vk_list`), and a warm makes them ([`warm_faded`]).

use std::sync::Weak;
use std::sync::mpsc::{Sender, channel};

use victory_vk::shader::pipeline::Pipeline;
use victory_vk::shader::{keep, quad_fade};

use super::*;

/// `VICTORY_VK_LOD_FADE` (on unless `0`; through `toggled!`, so an in-run A/B can flip it): whether
/// the title's quad mask is looked at.
pub(crate) fn lod_fade_on() -> bool {
    crate::toggled!("VICTORY_VK_LOD_FADE", on)
}

/// Bytes of the push block (`victory_vk`'s `MAX_PUSH`): the draw's word has to fit after the stages'.
const PUSH_BLOCK_BYTES: u32 = 256;

/// What became of the form of one set of bound formats: empty while it is asked for, then its
/// ticket, or `None` where there is none.
pub(super) type Asked = Arc<OnceLock<Option<Ticket>>>;

/// Forms asked of the compile pool, and pipelines that have none.
pub(crate) static FORMS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Work the recording threads do not wait for.
enum Job {
    /// A pipeline's form: its stages in link order, its key without the mask.
    Form {
        b: &'static Backend,
        stages: Vec<Arc<Prepared>>,
        /// Gives the last stage, where that is still to be made.
        last: Option<Last>,
        key: Box<GraphicsKey>,
        asked: Asked,
    },
    /// Whether one of the stages writes memory.
    Writes {
        stages: Vec<Arc<Prepared>>,
        writes: Arc<OnceLock<bool>>,
    },
}

type Last = Box<dyn FnOnce() -> Result<Arc<Prepared>, Why> + Send>;

fn hand_over(job: Job) {
    static WORK: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    let work = WORK.get_or_init(|| {
        let (give, take) = channel::<Job>();
        let made = std::thread::Builder::new()
            .name("vk-quad-fade".into())
            .spawn(move || {
                victory_vk::background_thread();
                for job in take {
                    run(job);
                }
            });
        if let Err(e) = made {
            tracing::error!(error = %e, "vk: no thread for the forms of pipelines that fade");
        }
        Mutex::new(give)
    });
    // (without the thread nothing is ever made, and every fade is drawn whole)
    let _ = lock(work).send(job);
}

fn run(job: Job) {
    match job {
        Job::Form {
            b,
            mut stages,
            last,
            key,
            asked,
        } => {
            let whole = last.map_or(Ok(()), |last| last().map(|p| stages.push(p)));
            let made = whole.and_then(|()| form(b, &stages, *key));
            FORMS[usize::from(made.is_err())].fetch_add(1, Ordering::Relaxed);
            if let Err(why) = &made {
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(%why, "vk: a pipeline without a form that fades is drawn whole (logged for the first 16)");
                }
            }
            let _ = asked.set(made.ok());
        }
        Job::Writes { stages, writes } => {
            let writes_memory = |p: &Arc<Prepared>| match p.spirv.get() {
                Ok(s) => victory_vk::shader::pipeline::writes_storage(&s.words),
                Err(_) => true,
            };
            let _ = writes.set(stages.iter().any(writes_memory));
        }
    }
}

/// The ticket of the pipeline of `key` with a pixel program that looks at the mask.
fn form(b: &Backend, stages: &[Arc<Prepared>], key: GraphicsKey) -> Result<Ticket, Why> {
    let Form { key, programs, own } = form_of(b, stages, key)?;
    Ok(b.compile.graphics_with(&key, programs, Some(&own)))
}

/// What the compile pool is asked for: a pipeline whose pixel program looks at the mask.
struct Form {
    key: GraphicsKey,
    programs: Vec<(Stage, Arc<Spirv>, RootLayout)>,
    /// Where the mask lies in the push block.
    own: RootLayout,
}

/// The form of the pipeline of `key`, made of `stages`.
fn form_of(b: &Backend, stages: &[Arc<Prepared>], mut key: GraphicsKey) -> Result<Form, Why> {
    let ends = stages
        .iter()
        .map(|p| p.root.push_base + p.root.push_bytes());
    let at = ends.max().unwrap_or(0).next_multiple_of(4);
    if at + 4 > PUSH_BLOCK_BYTES {
        return Err(format!(
            "no room for the mask after {at} bytes of arguments"
        ));
    }
    let d = &key.depth_stencil;
    let writes_depth = d.depth_write || d.stencil.is_some() && d.stencil_write_mask != 0;
    let mut programs = Vec::with_capacity(stages.len() + 1);
    for p in stages {
        let mut spirv = p.spirv.get().map_err(|e| e.to_string())?;
        if p.stage == Stage::Pixel {
            let (own, hash) = masked(b, p.hash, &spirv, at, writes_depth)?;
            spirv = own;
            for s in key.stages.iter_mut().filter(|s| s.0 == Stage::Pixel) {
                s.1 = hash;
            }
        }
        programs.push((p.stage, spirv, p.root.clone()));
    }
    if !stages.iter().any(|p| p.stage == Stage::Pixel) {
        let words = quad_fade::mask_only(at);
        let hash = name(&[0; 32], at, false);
        let spirv = Arc::new(Spirv {
            words,
            wave_size: 0,
        });
        key.stages.insert(1, (Stage::Pixel, hash));
        programs.insert(1, (Stage::Pixel, spirv, RootLayout::default()));
    }
    let own = RootLayout {
        push_base: at,
        user_data_words: 1,
        ..RootLayout::default()
    };
    Ok(Form { key, programs, own })
}

/// `victory warm`: the form of `pso` that [`faded`] asks for with the same arguments, made into the
/// driver's cache on this thread, and let go.
pub(crate) fn warm_faded(
    pso: &VkPso,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Result<Warmed, NotWarmed> {
    let made = || {
        let (g, state) = pso.drawable()?;
        let (stages, key) = stages_and_key(pso.b, g, state, colors, depth, samples, ia_rects)?;
        form_of(pso.b, &stages, key)
    };
    let form = made().map_err(NotWarmed::Refused)?;
    pso.b
        .compile
        .warm_graphics(&form.key, &form.programs, Some(&form.own))
        .map_err(|e| NotWarmed::Failed(e.to_string()))
}

/// The stages in link order and the key of `g` (its `state`) drawn with these arguments, without
/// the mask.
fn stages_and_key(
    b: &'static Backend,
    g: &GraphicsPso,
    state: &PsoState,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Result<(Vec<Arc<Prepared>>, GraphicsKey), Why> {
    let rects = state.topology == RECTANGLES || ia_rects;
    let bound = Bound::new(colors, depth, samples).with_rects(rects);
    let stages = g.all_stages(b, rects)?;
    let hashes = stages.iter().map(|p| (p.stage, p.hash)).collect();
    let key = key_of(state, &bound, hashes, &g.locations)?;
    Ok((stages, key))
}

/// The key of pixel program `of` with a mask at `at`.
fn name(of: &[u8; 32], at: u32, writes_depth: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"quad-fade/1");
    h.update(of);
    h.update(&at.to_le_bytes());
    h.update(&[u8::from(writes_depth)]);
    *h.finalize().as_bytes()
}

/// `quad_fade::masked` of the pixel program `spirv` (its key: `of`) and the key it goes by, made
/// once for all the pipelines that use it.
fn masked(
    b: &Backend,
    of: [u8; 32],
    spirv: &Spirv,
    at: u32,
    writes_depth: bool,
) -> Result<(Arc<Spirv>, [u8; 32]), Why> {
    static MADE: OnceLock<Mutex<HashMap<[u8; 32], Weak<Spirv>>>> = OnceLock::new();
    let made = MADE.get_or_init(Default::default);
    let hash = name(&of, at, writes_depth);
    if let Some(s) = lock(made).get(&hash).and_then(Weak::upgrade) {
        return Ok((s, hash));
    }
    let words = quad_fade::masked(&spirv.words, at, writes_depth).map_err(|e| e.to_string())?;
    let s = Arc::new(Spirv {
        words,
        wave_size: spirv.wave_size,
    });
    // As the stages' own words: from the cache again when they are wanted again (`keep`).
    let entry = Key(hash);
    if keep::on() && (b.cache.has(&entry) || b.cache.put(&entry, &s).is_ok()) {
        keep::set_origin(&s, &b.cache, entry);
    }
    lock(made).insert(hash, Arc::downgrade(&s));
    Ok((s, hash))
}

/// The form of `pso` that leaves out the pixels whose bits the draw's own word has clear
/// (`Stage::Compute`'s user data, `CompilePool::graphics_with`), drawn as [`graphics`] with the same
/// arguments; `None` while it is not made, or if it has none. Never waits.
pub(crate) fn faded(
    pso: &VkPso,
    colors: &[u32],
    depth: u32,
    samples: u32,
    ia_rects: bool,
) -> Option<Pipeline> {
    let (g, state) = pso.drawable().ok()?;
    let rects = state.topology == RECTANGLES || ia_rects;
    let bound = Bound::new(colors, depth, samples).with_rects(rects);
    let found = |f: &[(Bound, Asked)]| f.iter().find(|(b, _)| *b == bound).map(|(_, a)| a.clone());
    let known = found(&lock(&g.faded));
    let asked = known.unwrap_or_else(|| {
        let asked = Asked::default();
        let _asking = victory_vk::shader::cache::Asking::begin();
        // A rectangle stage that is not made is this work's thread's to make.
        let unmade = if rects && keep::async_read() {
            g.rect(pso.b).ok().filter(|r| r.made().is_none())
        } else {
            None
        };
        let found = if unmade.is_some() {
            let mut hashes: Vec<_> = g.stages.iter().map(|p| (p.stage, p.hash)).collect();
            hashes.push((Stage::Geometry, rect::name(&g.stages)));
            key_of(state, &bound, hashes, &g.locations).map(|key| (g.stages.to_vec(), key))
        } else {
            stages_and_key(pso.b, g, state, colors, depth, samples, ia_rects)
        };
        match found {
            Ok((stages, key)) => {
                let (shaders, noted, formats) = (g.shaders.clone(), state.clone(), colors.to_vec());
                let note = move || {
                    #[cfg(windows)]
                    crate::pipeline::vk_warm::note_faded(
                        &shaders, &noted, &formats, depth, samples, ia_rects,
                    );
                    #[cfg(not(windows))]
                    let _ = (shaders, noted, formats);
                };
                let last = match unmade.cloned() {
                    Some(rect) => Some(Box::new(move || rect.get().inspect(|_| note())) as Last),
                    None => {
                        note();
                        None
                    }
                };
                hand_over(Job::Form {
                    b: pso.b,
                    stages,
                    last,
                    key: Box::new(key),
                    asked: asked.clone(),
                });
            }
            // (the whole form says why)
            Err(_) => drop(asked.set(None)),
        }
        // (Two recordings at once may both have asked: the pool gives both one
        // ticket, and the later one's is kept, as a map did.)
        let mut faded = lock(&g.faded);
        faded.retain(|(b, _)| *b != bound);
        faded.push((bound.clone(), asked.clone()));
        asked
    });
    let ticket = (*asked.get()?)?;
    pso.b.compile.get(ticket)?.ok()
}

impl VkPso {
    /// Whether a stage before the pixels writes memory, so that a draw matters even where no pixel
    /// of it is left. `None` until that is known (the first call asks).
    pub(crate) fn writes_before_pixels(&self) -> Option<bool> {
        let (g, _) = self.drawable().ok()?;
        let mut first = false;
        let writes = g.writes.get_or_init(|| {
            first = true;
            Default::default()
        });
        if first {
            let mut stages = g.stages.to_vec();
            stages.retain(|p| p.stage != Stage::Pixel);
            hand_over(Job::Writes {
                stages,
                writes: writes.clone(),
            });
        }
        writes.get().copied()
    }
}
