//! What a draw asks of its pipeline, found once a recording for each
//! (`VICTORY_VK_DRAW_FACTS`, on; `=0`: at every change of pipeline, as before).
//!
//! In a dense scene two draws of three have another pipeline than the one
//! before, but one that the recording drew with already. Each change read the
//! pipeline's state, its stages, each stage's shader, that shader's translation,
//! facts and hash: a dozen lines that the processor no longer had. All that a
//! draw needs of them is here, with the pipeline that was resolved, in three.
//!
//! Invariant: a pipeline that a recording drew with is alive until the list has
//! run (as for [`PipeCache`]), so an entry holds for the recording it is of.

use super::*;

/// The switch, read at a recording's begin.
pub(in crate::vklist) fn draw_facts_on() -> bool {
    crate::toggled!("VICTORY_VK_DRAW_FACTS", on)
}

/// What a draw asks of a graphics pipeline whose stages all have a shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::vklist) struct DrawFacts {
    /// The vertex slots that the input layout reads.
    pub(super) used: u32,
    /// Stages.
    pub(super) stages: u8,
    /// It has a mesh stage.
    pub(super) mesh: bool,
    /// It declares rectangles.
    pub(super) rect: bool,
    /// A decoration-bake shader is among its own.
    pub(super) bake: bool,
    /// It is the mirrors' TAA ([`mirror_cbv`]).
    pub(super) mirror: bool,
    /// Some shader reaches a UAV through a table.
    pub(super) table_uavs: bool,
    /// Every shader has a translation.
    pub(super) translated: bool,
    /// [`facts_uav_roots`].
    pub(super) uav_roots: Option<u64>,
    /// Per stage, the index of its shader.
    pub(super) shader: [u8; MEMO_STAGES],
}

impl DrawFacts {
    fn of(this: This) -> Option<DrawFacts> {
        let vk = crate::pipeline::vk_of(this)?;
        let shaders = crate::pipeline::shaders_of(this);
        let stages = vk.stages();
        if stages.is_empty() || stages.len() > MEMO_STAGES || shaders.len() > usize::from(u8::MAX) {
            return None;
        }
        let mut shader = [0; MEMO_STAGES];
        for (to, p) in shader.iter_mut().zip(stages) {
            // (No two stages' names begin alike: one byte, not a string.)
            let first = |name: &str| name.as_bytes().first().copied();
            let name = first(stage_name(p.stage));
            *to = shaders.iter().position(|s| first(s.stage) == name)? as u8;
        }
        let state = vk.state();
        Some(DrawFacts {
            used: state
                .map_or(&[][..], |s| &s.inputs[..])
                .iter()
                .filter(|e| e.slot < 32)
                .fold(0, |m, e| m | 1 << e.slot),
            stages: stages.len() as u8,
            mesh: stages.iter().any(|s| s.stage == Stage::Mesh),
            rect: state.is_some_and(|s| crate::vkpipe::is_rect_type(s.topology)),
            bake: shaders.iter().any(|s| s.is_bake),
            mirror: mirror_cbv::is_mirror_taa(shaders),
            table_uavs: shaders
                .iter()
                .any(|s| s.vk_facts().is_none_or(|f| !f.table_uavs.is_empty())),
            translated: shaders.iter().all(|s| s.translated().is_some()),
            uav_roots: facts_uav_roots(shaders),
            shader,
        })
    }
}

/// The pipeline last drawn with in one set of targets: their generation
/// ([`Side::targets_gen`]), whether as rectangles, and it.
type Drawn = (u64, bool, Pipeline);

struct Entry {
    filling: u64,
    pipeline: usize,
    facts: DrawFacts,
    drawn: Option<Drawn>,
}

/// A recording's [`DrawFacts`] by pipeline, each in one of two places. The
/// places are made when the first goes in; each says for which filling it is.
pub(in crate::vklist) struct FactsCache {
    places: Vec<Option<Entry>>,
    filling: u64,
    /// The place [`FactsCache::get`] found or took last.
    at: usize,
}

const PLACES: usize = 64;

/// A pipeline's first place: from the high bits of the product, as pipelines
/// lie at multiples of their size. The second is beside it.
fn place(pipeline: usize) -> usize {
    ((pipeline as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize % PLACES
}

impl FactsCache {
    pub(in crate::vklist) fn new() -> FactsCache {
        FactsCache {
            places: Vec::new(),
            filling: 0,
            at: 0,
        }
    }

    pub(in crate::vklist) fn clear(&mut self) {
        self.filling += 1;
    }

    /// The entry of this filling at `at`.
    #[inline]
    fn filled(&self, at: usize) -> Option<&Entry> {
        let e = self.places.get(at)?.as_ref()?;
        (e.filling == self.filling).then_some(e)
    }

    /// The facts of `pipeline`, found now if this recording has not (`None`: it
    /// is none that they are kept of).
    #[inline]
    pub(super) fn get(&mut self, pipeline: usize) -> Option<DrawFacts> {
        let first = place(pipeline);
        for at in [first, first ^ 1] {
            if let Some(e) = self.filled(at)
                && e.pipeline == pipeline
            {
                let facts = e.facts;
                self.at = at;
                return Some(facts);
            }
        }
        self.find(pipeline)
    }

    #[inline(never)]
    fn find(&mut self, pipeline: usize) -> Option<DrawFacts> {
        let facts = DrawFacts::of(pipeline as This)?;
        if self.places.is_empty() {
            self.places.resize_with(PLACES, || None);
        }
        let first = place(pipeline);
        // Beside one that is there, or in the place not used last.
        let at = match (self.filled(first), self.filled(first ^ 1)) {
            (None, _) => first,
            (_, None) => first ^ 1,
            _ if self.at == first => first ^ 1,
            _ => first,
        };
        self.places[at] = Some(Entry {
            filling: self.filling,
            pipeline,
            facts,
            drawn: None,
        });
        self.at = at;
        Some(facts)
    }

    /// The pipeline resolved for `pipeline`, which [`FactsCache::get`] was just
    /// asked for, in the targets of generation `targets`.
    #[inline]
    pub(super) fn drawn(&self, pipeline: usize, targets: u64, rects: bool) -> Option<&Pipeline> {
        let e = self.filled(self.at)?;
        let (t, r, p) = e.drawn.as_ref()?;
        (e.pipeline == pipeline && (*t, *r) == (targets, rects)).then_some(p)
    }

    /// `p` is what [`FactsCache::drawn`] was asked for.
    pub(super) fn drew(&mut self, pipeline: usize, targets: u64, rects: bool, p: Pipeline) {
        let filling = self.filling;
        if let Some(Some(e)) = self.places.get_mut(self.at)
            && e.pipeline == pipeline
            && e.filling == filling
        {
            e.drawn = Some((targets, rects, p));
        }
    }
}

/// Whether none of the diagnostics that look at every draw is on: the watched
/// textures and shaders, the readers of a texture, the UAV targets' log, the
/// recorder's chain trace. (Each is of the environment.)
pub(in crate::vklist) fn quiet() -> bool {
    static QUIET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *QUIET.get_or_init(|| {
        !crate::vk_tex::alias_watch::on()
            && watch().is_empty()
            && readers_of().is_empty()
            && !flip::uav_targets_on()
            && !victory_vk::list::chain_trace::on()
    })
}
