//! Mesh stages without the outputs that nothing reads
//! (`VICTORY_VK_MESH_TRIM`, [`spirv`]).
//!
//! The card sets memory aside for all that a mesh program declares, from the
//! start of a meshlet until its triangles are set up. NVIDIA's driver leaves
//! out by itself what the pixel program of a pipeline does not declare, once
//! the pipeline is whole or its optimised link is there. It leaves out nothing
//! where there is no pixel program: depth and shadow passes. So by default
//! those pipelines alone get a trimmed mesh stage.
//!
//! With `all` the pipelines with a pixel program get one too, which only their
//! fast links gain from. It costs them the mesh stage's library, which pixel
//! programs that read different outputs then no longer share.
//!
//! A trimmed stage goes by a name of its own, made from its words: pipelines
//! with one mesh program and pixel programs that read different outputs never
//! meet in a key, and those that leave out the same share one stage.

use std::sync::Weak;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use victory_vk::shader::keep;

use super::*;

#[path = "meshtrim/spirv.rs"]
mod spirv;

use spirv::{Reads, Stats, trim};

/// Which pipelines get a trimmed mesh stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Which {
    None,
    /// Those without a pixel program.
    NoPixels,
    All,
}

/// `VICTORY_VK_MESH_TRIM`: `0` none, `all` every one, else those without a
/// pixel program.
pub(super) fn which() -> Which {
    static WHICH: OnceLock<Which> = OnceLock::new();
    *WHICH.get_or_init(|| which_of(std::env::var("VICTORY_VK_MESH_TRIM").ok().as_deref()))
}

fn which_of(value: Option<&str>) -> Which {
    match value.map(str::trim) {
        Some("0") => Which::None,
        Some("all") => Which::All,
        _ => Which::NoPixels,
    }
}

/// What the warm-up's stamp says of the switch: nothing for the default.
pub(crate) fn mesh_trim_stamp(value: Option<&str>) -> Option<&'static str> {
    match which_of(value) {
        Which::None => Some("mesh-trim=0"),
        Which::NoPixels => None,
        Which::All => Some("mesh-trim=all"),
    }
}

/// Pipelines with a trimmed mesh stage, the components their mesh programs
/// handed on before and after, and the microseconds it took to see to that
/// (the pipelines with nothing to trim included).
static TRIMMED: AtomicU64 = AtomicU64::new(0);
static BEFORE: AtomicU64 = AtomicU64::new(0);
static AFTER: AtomicU64 = AtomicU64::new(0);
static MICROS: AtomicU64 = AtomicU64::new(0);

/// Puts a trimmed mesh stage in the place of that of `stages` (a pipeline's,
/// all of them), if it has one and `which` wants it. A stage that cannot be
/// trimmed stays as it is.
pub(super) fn trim_mesh(b: &Backend, stages: &mut [Arc<Prepared>], shader: &Shader, which: Which) {
    let Some(at) = stages.iter().position(|p| p.stage == Stage::Mesh) else {
        return;
    };
    let pixel = stages
        .iter()
        .find(|p| p.stage == Stage::Pixel)
        .map(|p| &**p);
    if which == Which::None || which == Which::NoPixels && pixel.is_some() {
        return;
    }
    let began = Instant::now();
    let made = trimmed(b, &stages[at], pixel);
    let us = began.elapsed().as_micros() as u64;
    let us = MICROS.fetch_add(us, Relaxed) + us;
    let Some((stage, stats)) = made else {
        return;
    };
    let n = TRIMMED.fetch_add(1, Relaxed) + 1;
    let before = BEFORE.fetch_add(stats.before.into(), Relaxed) + u64::from(stats.before);
    let after = AFTER.fetch_add(stats.after.into(), Relaxed) + u64::from(stats.after);
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            trimmed_pipelines = n,
            outputs_before = before,
            outputs_after = after,
            us,
            "vk: mesh programs without the outputs that nothing reads (components)"
        );
    }
    // (`VICTORY_VK_PIPE_STATS_FILTER` knows a program by its words)
    if victory_vk::shader::pipeline::stats::on()
        && let Ok(spirv) = stage.spirv.get()
    {
        let name = shader.program_name();
        victory_vk::shader::pipeline::stats::note_program(&spirv, name.as_deref(), &shader.hash);
    }
    stages[at] = share_stage(stage);
}

/// `mesh` without what `pixel` (none: nothing) does not read; `None` where
/// that is nothing.
fn trimmed(b: &Backend, mesh: &Prepared, pixel: Option<&Prepared>) -> Option<(Prepared, Stats)> {
    let reads = match pixel {
        Some(p) => Reads::of_pixel(&p.spirv.get().ok()?.words)?,
        None => Reads::nothing(),
    };
    let whole = mesh.spirv.get().ok()?;
    let (words, stats) = trim(&whole.words, &reads)?;
    let hash = name(&mesh.hash, &words);
    let stage = Prepared {
        stage: Stage::Mesh,
        spirv: Kept::new(shared(b, hash, words, whole.wave_size)),
        root: mesh.root.clone(),
        hash,
    };
    Some((stage, stats))
}

/// The key of the program `words` that was made of program `of`.
fn name(of: &[u8; 32], words: &[u32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"mesh-trim/1");
    h.update(of);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    h.update(&bytes);
    *h.finalize().as_bytes()
}

/// The one `Spirv` of the program that goes by `hash`, for all the pipelines
/// that use it.
fn shared(b: &Backend, hash: [u8; 32], words: Vec<u32>, wave_size: u32) -> Arc<Spirv> {
    static MADE: OnceLock<Mutex<HashMap<[u8; 32], Weak<Spirv>>>> = OnceLock::new();
    let made = MADE.get_or_init(Default::default);
    if let Some(s) = lock(made).get(&hash).and_then(Weak::upgrade) {
        return s;
    }
    let s = Arc::new(Spirv { words, wave_size });
    // As the stages' own words: from the cache again when they are wanted again (`keep`).
    let entry = Key(hash);
    if keep::on() && (b.cache.has(&entry) || b.cache.put(&entry, &s).is_ok()) {
        keep::set_origin(&s, &b.cache, entry);
    }
    lock(made).insert(hash, Arc::downgrade(&s));
    s
}

#[cfg(test)]
#[path = "meshtrim/fixtures.rs"]
mod fixtures;

#[cfg(test)]
#[path = "meshtrim/tests.rs"]
mod tests;
