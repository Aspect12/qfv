//! `VICTORY_VK_DYNAMIC_PSO` (default off: every state is baked; `=1` on):
//! D3D12 pipelines that differ only in culling, winding, depth bias, depth
//! test, stencil or strip cut share one `VkPipeline`.
//!
//! Off because a dense drive has next to nothing to share (runs 2952 and
//! 2953): 0.18 to 0.23 % of the pipelines set, some 5 binds a frame, for some
//! 600 more `vkCmdSet*` a frame and 100 ns more a bind.
//!
//! A bind of another pipeline is a flat ~650 ns in NVIDIA's driver, whatever
//! the two differ in. Vulkan 1.3 has these states dynamic with no feature or
//! extension to ask for, so they are left out of the key a pipeline is made
//! by ([`split`]) and the recorder sets the ones that change
//! (`list::fixed`).
//!
//! What stays baked: the topology's class (only a card with
//! `dynamicPrimitiveTopologyUnrestricted` may change it), fill mode, depth
//! clip, conservative rasterization, samples and blending. A key whose
//! constant bias is in D24's units on a float target (`Raster::depth_bias_d24`,
//! AMD) stays whole: `vkCmdSetDepthBias` has no representation to give.
//!
//! A pipeline's fixed state is kept once a process and named by a number
//! ([`Pipeline::fixed`]), which is also part of its ticket: the pool has one
//! slot for the shared pipeline and needs no other for its states.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use ash::vk;

use super::{DYNAMIC_STATES, DepthStencil, GraphicsKey, Pipeline, StencilFace, lock};
use crate::shader::layout::Stage;

/// `VICTORY_VK_DYNAMIC_PSO`, read once.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_on(std::env::var("VICTORY_VK_DYNAMIC_PSO").ok().as_deref()))
}

/// What the switch's value `v` says (the warm stamp asks too).
pub fn switch_on(v: Option<&str>) -> bool {
    v.is_some_and(|v| v.trim() == "1")
}

/// The states a pipeline of a [`split`] key has dynamic besides
/// [`DYNAMIC_STATES`]. All are core Vulkan 1.3.
const MORE: [vk::DynamicState; 12] = [
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
];

/// The dynamic states of a pipeline or a shader library: `dynamic` as
/// [`split`] said of its key, `mesh` whether it has a mesh program.
///
/// A mesh pipeline may not have the input assembly's
/// (VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065 and -07066). With
/// them NVIDIA's driver (595.99) loses the depth bias of a baked mesh pipeline
/// that is bound after one without a bias. So they are left out whatever the
/// switch says.
pub(super) fn states(dynamic: bool, mesh: bool) -> Vec<vk::DynamicState> {
    let mut v = DYNAMIC_STATES.to_vec();
    if dynamic {
        v.extend(MORE);
    }
    if mesh {
        v.retain(|&s| {
            s != vk::DynamicState::PRIMITIVE_TOPOLOGY
                && s != vk::DynamicState::PRIMITIVE_RESTART_ENABLE
        });
    }
    v
}

/// The fixed-function state that [`split`] takes out of a key. The words
/// compare fast; the recorder reads them through the methods.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FixedState {
    /// Bits 0-1 the culled faces, then one bit each: [`Self::FRONT_CCW`] and
    /// on; bits 8-10 the depth comparison.
    pub(crate) bits: u32,
    /// Constant, clamp and slope (f32 bits); 0 without `BIAS`.
    pub(crate) bias: [u32; 3],
    /// Front, then back: fail, pass, depth fail, comparison (3 bits each);
    /// then the read and the write mask. 0 without `STENCIL`.
    pub(crate) stencil: u64,
}

impl FixedState {
    pub(crate) const CULL: u32 = 3;
    pub(crate) const FRONT_CCW: u32 = 1 << 2;
    pub(crate) const BIAS: u32 = 1 << 3;
    pub(crate) const DEPTH_TEST: u32 = 1 << 4;
    pub(crate) const DEPTH_WRITE: u32 = 1 << 5;
    pub(crate) const BOUNDS: u32 = 1 << 6;
    pub(crate) const STENCIL: u32 = 1 << 7;
    pub(crate) const COMPARE_AT: u32 = 8;
    pub(crate) const COMPARE: u32 = 7 << Self::COMPARE_AT;
    /// Not set as it is: the recorder makes primitive restart of it and the
    /// topology.
    const STRIP_CUT: u32 = 1 << 11;

    fn of(k: &GraphicsKey) -> FixedState {
        let (r, d) = (&k.raster, &k.depth_stencil);
        let bit = |on: bool, bit: u32| if on { bit } else { 0 };
        let face = |f: &StencilFace| {
            [
                f.fail.as_raw(),
                f.pass.as_raw(),
                f.depth_fail.as_raw(),
                f.compare.as_raw(),
            ]
            .iter()
            .rev()
            .fold(0u64, |v, &op| v << 3 | (op as u64 & 7))
        };
        FixedState {
            bits: (r.cull.as_raw() & Self::CULL)
                | bit(r.front_ccw, Self::FRONT_CCW)
                | bit(r.depth_bias.is_some(), Self::BIAS)
                | bit(d.depth_test, Self::DEPTH_TEST)
                | bit(d.depth_write, Self::DEPTH_WRITE)
                | bit(d.depth_bounds_test, Self::BOUNDS)
                | bit(d.stencil.is_some(), Self::STENCIL)
                | (d.depth_compare.as_raw() as u32 & 7) << Self::COMPARE_AT
                | bit(k.strip_cut, Self::STRIP_CUT),
            bias: r.depth_bias.map_or([0; 3], |(c, m, s)| [c, m, s]),
            stencil: d.stencil.as_ref().map_or(0, |(front, back)| {
                face(front)
                    | face(back) << 12
                    | u64::from(d.stencil_read_mask) << 24
                    | u64::from(d.stencil_write_mask) << 32
            }),
        }
    }

    pub fn strip_cut(&self) -> bool {
        self.bits & Self::STRIP_CUT != 0
    }

    pub fn cull(&self) -> vk::CullModeFlags {
        vk::CullModeFlags::from_raw(self.bits & Self::CULL)
    }

    pub fn front_face(&self) -> vk::FrontFace {
        if self.bits & Self::FRONT_CCW != 0 {
            vk::FrontFace::COUNTER_CLOCKWISE
        } else {
            vk::FrontFace::CLOCKWISE
        }
    }

    pub fn compare(&self) -> vk::CompareOp {
        vk::CompareOp::from_raw(((self.bits & Self::COMPARE) >> Self::COMPARE_AT) as i32)
    }

    /// The front face's stencil state, then the back's.
    pub fn stencil_faces(&self) -> [StencilFace; 2] {
        [0, 12].map(|at| {
            let op = |i: u32| (self.stencil >> (at + i * 3) & 7) as i32;
            StencilFace {
                fail: vk::StencilOp::from_raw(op(0)),
                pass: vk::StencilOp::from_raw(op(1)),
                depth_fail: vk::StencilOp::from_raw(op(2)),
                compare: vk::CompareOp::from_raw(op(3)),
            }
        })
    }

    /// The stencil read and write masks.
    pub fn stencil_masks(&self) -> (u32, u32) {
        let mask = |at: u32| (self.stencil >> at) as u32 & 0xFF;
        (mask(24), mask(32))
    }
}

/// What the recorders did ([`COUNTS`]): graphics pipelines set that had to be
/// bound; those that differed from the set one in dynamic state only (binds
/// saved); and the commands that set such state.
pub(crate) const BINDS: usize = 0;
pub(crate) const SHARED: usize = 1;
pub(crate) const SETS: usize = 2;
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A recording's counts, added when it ends.
pub(crate) fn count(own: &[u64; 3]) {
    for (c, &n) in COUNTS.iter().zip(own).filter(|(_, n)| **n != 0) {
        c.fetch_add(n, Ordering::Relaxed);
    }
}

/// The counts since the last call, for the line every 600 frames; `pipelines`
/// is what the pool made for `asked` keys. What sharing saves is `shared`
/// binds, and what it costs is `sets` commands.
pub(super) fn report(dynamic: bool, asked: usize, pipelines: usize) {
    let [binds, shared, sets] = [BINDS, SHARED, SETS].map(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    tracing::info!(
        dynamic,
        asked,
        pipelines,
        states = STATES.iter().take_while(|s| s.get().is_some()).count(),
        binds,
        shared,
        sets,
        "vk dynamic pso (600 frames)"
    );
}

/// Most states kept. (A key's state past them stays baked into its pipeline.)
const MOST: usize = 4096;

/// The states seen, by number less one.
static STATES: [OnceLock<FixedState>; MOST] = [const { OnceLock::new() }; MOST];

/// The state numbered `id`; `None` for 0.
#[inline]
pub(crate) fn state(id: u16) -> Option<&'static FixedState> {
    STATES.get(usize::from(id).checked_sub(1)?)?.get()
}

/// The number of `s` (1 and on); `None`: no room.
fn number(s: FixedState) -> Option<u16> {
    static SEEN: OnceLock<Mutex<HashMap<FixedState, u16>>> = OnceLock::new();
    let mut seen = lock(SEEN.get_or_init(Mutex::default));
    if let Some(&id) = seen.get(&s) {
        return Some(id);
    }
    let at = seen.len();
    let _ = STATES.get(at)?.set(s);
    let id = at as u16 + 1;
    seen.insert(s, id);
    Some(id)
}

/// The key of the pipeline that `key`'s is drawn with, and the number of the
/// state to set beside it; `None`: `key` itself, with all of its state baked.
pub(super) fn split(key: &GraphicsKey) -> Option<(GraphicsKey, u16)> {
    if key.raster.depth_bias_d24 {
        return None;
    }
    let id = number(FixedState::of(key))?;
    let mut k = key.clone();
    k.raster.cull = vk::CullModeFlags::NONE;
    k.raster.front_ccw = false;
    k.raster.depth_bias = None;
    k.depth_stencil = DepthStencil {
        depth_test: false,
        depth_write: false,
        depth_compare: vk::CompareOp::ALWAYS,
        depth_bounds_test: false,
        stencil: None,
        stencil_read_mask: 0xFF,
        stencil_write_mask: 0xFF,
    };
    k.strip_cut = false;
    Some((k, id))
}

impl Pipeline {
    /// Where the state's number is: a graphics pipeline has no compute
    /// program, and no stage's `rooms_at` is read without `rooms`. (A field
    /// of its own would name it better; the pipeline is copied and compared
    /// at each bind, and is no larger so.)
    pub(super) const FIXED_AT: usize = Stage::Compute as usize;

    /// The number of the [`FixedState`] to set with this pipeline; 0: all of
    /// its state is baked.
    #[inline]
    pub fn fixed(&self) -> u16 {
        if self.bind_point == vk::PipelineBindPoint::GRAPHICS {
            self.push[Self::FIXED_AT].rooms_at
        } else {
            0
        }
    }

    /// The shared pipeline with the state numbered `id`.
    #[inline]
    pub(super) fn with_fixed(mut self, id: u16) -> Pipeline {
        if let Some(s) = state(id) {
            debug_assert_eq!(self.push[Self::FIXED_AT].rooms, 0);
            self.push[Self::FIXED_AT].rooms_at = id;
            self.strip_cut = s.strip_cut();
        }
        self
    }
}

#[cfg(test)]
impl super::CompilePool {
    /// The fast link of `key`'s libraries, which the caller destroys.
    pub(crate) fn fast_link(
        &self,
        key: &GraphicsKey,
        programs: Vec<(Stage, std::sync::Arc<super::Spirv>, super::RootLayout)>,
    ) -> super::Result<Pipeline> {
        let sh = &self.shared;
        let split = sh.split(key, None);
        let dynamic = split.is_some();
        let (key, id) = split.unwrap_or_else(|| (key.clone(), 0));
        let (push, push_bytes, layout) = sh.plan(&super::roots_with(&programs, None))?;
        let j = super::GfxJob {
            ticket: super::NO_ROOM,
            key,
            dynamic,
            programs: programs.into_iter().map(|(s, p, _)| (s, p)).collect(),
            push,
            push_bytes,
            layout,
        };
        let (p, _) = super::build_graphics(sh, &j, &mut super::Phases::default())?;
        Ok(p.with_fixed(id))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Blend, Raster};
    use super::*;

    fn key() -> GraphicsKey {
        GraphicsKey {
            stages: vec![(Stage::Vertex, [1; 32])],
            color_formats: vec![vk::Format::R8G8B8A8_UNORM],
            depth_format: vk::Format::D24_UNORM_S8_UINT,
            stencil_format: vk::Format::D24_UNORM_S8_UINT,
            samples: vk::SampleCountFlags::TYPE_1,
            sample_mask: !0,
            blend: vec![Blend {
                enable: false,
                color: Default::default(),
                alpha: Default::default(),
                write_mask: vk::ColorComponentFlags::RGBA,
                logic_op: None,
            }],
            alpha_to_coverage: false,
            raster: Raster {
                cull: vk::CullModeFlags::BACK,
                front_ccw: true,
                fill_wireframe: false,
                depth_bias: Some((1, 2, 3)),
                depth_bias_d24: false,
                depth_clip: true,
                conservative: false,
            },
            depth_stencil: DepthStencil {
                depth_test: true,
                depth_write: true,
                depth_compare: vk::CompareOp::GREATER_OR_EQUAL,
                depth_bounds_test: true,
                stencil: Some((face(1), face(4))),
                stencil_read_mask: 0xA5,
                stencil_write_mask: 0x3C,
            },
            vertex_input: Vec::new(),
            topology_class: vk::PrimitiveTopology::TRIANGLE_LIST,
            strip_cut: true,
            rect_list: false,
        }
    }

    fn face(n: i32) -> StencilFace {
        StencilFace {
            fail: vk::StencilOp::from_raw(n),
            pass: vk::StencilOp::from_raw(n + 1),
            depth_fail: vk::StencilOp::from_raw(n + 2),
            compare: vk::CompareOp::from_raw(n + 3),
        }
    }

    #[test]
    fn vk_cpu_the_switch_is_off_unless_turned_on() {
        assert!(switch_on(Some("1")) && switch_on(Some(" 1 ")));
        assert!(!switch_on(None) && !switch_on(Some("0")) && !switch_on(Some("")));
    }

    #[test]
    fn vk_cpu_a_mesh_pipeline_never_declares_the_input_assemblys_states() {
        let assembly = [
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
        ];
        for dynamic in [false, true] {
            let (mesh, vertex) = (states(dynamic, true), states(dynamic, false));
            assert!(assembly.iter().all(|s| !mesh.contains(s)));
            assert!(assembly.iter().all(|s| vertex.contains(s)));
            assert_eq!(mesh.len() + assembly.len(), vertex.len());
            assert_eq!(mesh.contains(&vk::DynamicState::CULL_MODE), dynamic);
        }
    }

    #[test]
    fn vk_cpu_a_fixed_state_says_what_the_key_said() {
        let k = key();
        let (_, id) = split(&k).unwrap();
        let s = state(id).unwrap();
        assert_eq!(s.cull(), k.raster.cull);
        assert_eq!(s.front_face(), vk::FrontFace::COUNTER_CLOCKWISE);
        assert_eq!(s.compare(), k.depth_stencil.depth_compare);
        assert_eq!(s.stencil_faces(), [face(1), face(4)]);
        assert_eq!(s.stencil_masks(), (0xA5, 0x3C));
        assert_eq!(s.bias, [1, 2, 3]);
        assert!(s.strip_cut());
        type F = FixedState;
        let on = F::BIAS | F::DEPTH_TEST | F::DEPTH_WRITE | F::BOUNDS | F::STENCIL;
        assert_eq!(s.bits & on, on);
        assert!(state(0).is_none());
    }

    #[test]
    fn vk_cpu_keys_that_differ_in_fixed_state_only_share_one() {
        let base = split(&key()).unwrap();
        assert_eq!(split(&key()).unwrap(), base);
        type Change = fn(&mut GraphicsKey);
        let shared: [Change; 12] = [
            |k| k.raster.cull = vk::CullModeFlags::FRONT,
            |k| k.raster.front_ccw = false,
            |k| k.raster.depth_bias = None,
            |k| k.raster.depth_bias = Some((1, 2, 4)),
            |k| k.depth_stencil.depth_test = false,
            |k| k.depth_stencil.depth_write = false,
            |k| k.depth_stencil.depth_compare = vk::CompareOp::LESS,
            |k| k.depth_stencil.depth_bounds_test = false,
            |k| k.depth_stencil.stencil = None,
            |k| k.depth_stencil.stencil = Some((face(1), face(3))),
            |k| k.depth_stencil.stencil_write_mask = 0xFF,
            |k| k.strip_cut = false,
        ];
        let mut ids = vec![base.1];
        for change in shared {
            let mut k = key();
            change(&mut k);
            let (k, id) = split(&k).unwrap();
            assert_eq!(k, base.0);
            assert!(!ids.contains(&id), "a state of its own");
            ids.push(id);
        }
        let own: [Change; 6] = [
            |k| k.stages[0].1 = [2; 32],
            |k| k.raster.fill_wireframe = true,
            |k| k.raster.depth_clip = false,
            |k| k.blend[0].enable = true,
            |k| k.depth_format = vk::Format::D32_SFLOAT_S8_UINT,
            |k| k.topology_class = vk::PrimitiveTopology::LINE_LIST,
        ];
        for change in own {
            let mut k = key();
            change(&mut k);
            let (k, id) = split(&k).unwrap();
            assert_ne!(k, base.0);
            assert_eq!(id, base.1);
        }
        // Its bias needs a representation that only a baked one can have.
        let mut k = key();
        k.raster.depth_bias_d24 = true;
        assert!(split(&k).is_none());
    }
}
