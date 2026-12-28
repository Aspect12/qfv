//! The rectangle list's geometry stage of a graphics PSO (victory-shader's
//! `rect_list_gs` of the vertex and pixel programs), after the other stages'
//! parts of the push block.
//!
//! It is made for the first draw that needs it, from the stages' DXIL, which
//! is read from the shader cache again (`VICTORY_VK_DXIL_DROP`), and through
//! the translation cache. That is no work for the thread that records the
//! draw: with `VICTORY_VK_PIPE_ASYNC_READ` a reader of the compile pool calls
//! [`Stage::get`], and the recording looks at [`Stage::made`] only.

use super::diet::share_stage;
use super::*;

/// One PSO's rectangle stage, made or still to be made.
#[derive(Clone)]
pub(crate) struct Stage(Arc<Inner>);

struct Inner {
    b: &'static Backend,
    /// The title's shaders (the stages are in `graphics_stages`' order).
    shaders: Box<[Arc<Shader>]>,
    root: RootLayout,
    made: OnceLock<Result<Arc<Prepared>, Why>>,
}

impl Stage {
    /// That of the PSO of `shaders`, translated as `stages`. Makes nothing.
    pub(super) fn new(
        b: &'static Backend,
        shaders: &[Arc<Shader>],
        stages: &[Arc<Prepared>],
    ) -> Stage {
        let ends = stages
            .iter()
            .map(|p| p.root.push_base + p.root.push_bytes());
        let mut root = RootLayout::for_title(&[], &[], &[], 0, true);
        root.push_base = ends.max().unwrap_or(0).next_multiple_of(8);
        Stage(Arc::new(Inner {
            b,
            shaders: shaders.into(),
            root,
            made: OnceLock::new(),
        }))
    }

    pub(super) fn root(&self) -> &RootLayout {
        &self.0.root
    }

    /// The stage, or why there is none; `None` while it is not made.
    pub(super) fn made(&self) -> Option<Result<Arc<Prepared>, Why>> {
        self.0.made.get().cloned()
    }

    /// The stage, made now if it is not (or waited for, if another thread is
    /// making it).
    pub(super) fn get(&self) -> Result<Arc<Prepared>, Why> {
        self.0.made.get_or_init(|| self.0.make()).clone()
    }
}

impl Inner {
    fn make(&self) -> Result<Arc<Prepared>, Why> {
        let stage_dxil = |want: &[&str]| {
            self.shaders
                .iter()
                .find(|s| want.contains(&s.stage))
                .map(|s| {
                    if s.dxil_kept().is_some() {
                        victory_vk::shader::cache::note_fs_read();
                    }
                    s.dxil_bytes()
                })
                .transpose()
        };
        let vs = stage_dxil(&["mesh", "vertex"])?.ok_or("no vertex shader")?;
        let ps = stage_dxil(&["pixel"])?;
        let ps = ps.as_deref();
        // Built straight to SPIR-V; a stage that cannot be made says why.
        let source = Source::Rect { vs: &vs, ps };
        let stage = victory_vk::shader::layout::Stage::Geometry;
        let (spirv, hash) = convert(self.b, source, stage, &self.root)
            .map_err(|e| format!("{WHY_RECT_NO_STAGE}: {e}"))?;
        Ok(share_stage(Prepared {
            stage,
            spirv: Kept::new(spirv),
            root: self.root.clone(),
            hash,
        }))
    }
}

/// The rectangle stage's entry in the key of a pipeline of `stages`: its own
/// key (`Prepared::hash`) is not known before it is made. It is made of these
/// stages' programs and nothing else, so what they are says which it is.
/// (Only the compile pool's keys in memory have it; the translation cache's
/// key is `convert`'s, as ever.)
pub(super) fn name(stages: &[Arc<Prepared>]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"rect-list-gs-of/1");
    for p in stages {
        h.update(&p.hash);
    }
    *h.finalize().as_bytes()
}
