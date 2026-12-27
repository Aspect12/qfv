//! The culling, depth bias, depth and stencil state of the set pipeline, where
//! it is not baked into it (`shader::pipeline::fixed`): what the command
//! buffer was last told, and the commands for what differs.

use ash::vk;

use super::*;
use crate::shader::pipeline::fixed::{BINDS, FixedState, SHARED, state};

/// What the command buffer holds.
#[derive(Clone, Copy, Default)]
pub(crate) struct Held {
    /// The number of the state that the last draw wanted ([`Pipeline::fixed`]);
    /// 0: none is held (a new command buffer, or a pipeline with these states
    /// baked was bound, which leaves them undefined).
    id: u16,
    /// The values set. Those that `bits` turns off may be an earlier state's.
    now: FixedState,
    /// Whether a bias and a stencil state were ever set.
    bias: bool,
    stencil: bool,
}

impl Held {
    /// Whether a draw with the state numbered `id` has something to set (or,
    /// for 0, to forget).
    #[inline]
    pub(super) fn lacks(&self, id: u16) -> bool {
        self.id != id
    }

    /// Sets on `cb` what state `id` needs and the command buffer does not
    /// hold. How many commands that took.
    ///
    /// # Safety
    /// `cb` is recording, and unless `id` is 0 the next draw's pipeline has
    /// these states dynamic.
    pub(crate) unsafe fn set(&mut self, d: &ash::Device, cb: vk::CommandBuffer, id: u16) -> u64 {
        let Some(want) = state(id) else {
            *self = Held::default();
            return 0;
        };
        type F = FixedState;
        let mut bits = want.bits;
        let changed = if self.id == 0 {
            !0
        } else {
            // With the depth test off nothing reads the comparison or the
            // write switch: whatever is set stays.
            if bits & F::DEPTH_TEST == 0 {
                let idle = F::COMPARE | F::DEPTH_WRITE;
                bits = bits & !idle | self.now.bits & idle;
            }
            bits ^ self.now.bits
        };
        let mut n = 0;
        let on = |bit: u32| bits & bit != 0;
        // SAFETY: the caller's.
        unsafe {
            if changed & F::CULL != 0 {
                d.cmd_set_cull_mode(cb, want.cull());
                n += 1;
            }
            if changed & F::FRONT_CCW != 0 {
                d.cmd_set_front_face(cb, want.front_face());
                n += 1;
            }
            if changed & F::DEPTH_TEST != 0 {
                d.cmd_set_depth_test_enable(cb, on(F::DEPTH_TEST));
                n += 1;
            }
            if changed & F::DEPTH_WRITE != 0 {
                d.cmd_set_depth_write_enable(cb, on(F::DEPTH_WRITE));
                n += 1;
            }
            if changed & F::COMPARE != 0 {
                d.cmd_set_depth_compare_op(cb, want.compare());
                n += 1;
            }
            if changed & F::BOUNDS != 0 {
                d.cmd_set_depth_bounds_test_enable(cb, on(F::BOUNDS));
                n += 1;
            }
            if changed & F::BIAS != 0 {
                d.cmd_set_depth_bias_enable(cb, on(F::BIAS));
                n += 1;
            }
            if on(F::BIAS) && (!self.bias || self.now.bias != want.bias) {
                let [constant, clamp, slope] = want.bias.map(f32::from_bits);
                d.cmd_set_depth_bias(cb, constant, clamp, slope);
                (self.bias, self.now.bias) = (true, want.bias);
                n += 1;
            }
            if changed & F::STENCIL != 0 {
                d.cmd_set_stencil_test_enable(cb, on(F::STENCIL));
                n += 1;
            }
            if on(F::STENCIL) && (!self.stencil || self.now.stencil != want.stencil) {
                n += self.set_stencil(d, cb, want);
            }
        }
        self.now.bits = bits;
        self.id = id;
        n
    }

    /// The faces' operations and the masks that differ.
    ///
    /// # Safety
    /// As [`Self::set`].
    unsafe fn set_stencil(
        &mut self,
        d: &ash::Device,
        cb: vk::CommandBuffer,
        want: &FixedState,
    ) -> u64 {
        use vk::StencilFaceFlags as Face;
        let (new, was) = (want.stencil_faces(), self.now.stencil_faces());
        let (read, write) = want.stencil_masks();
        let (old_read, old_write) = self.now.stencil_masks();
        let all = !self.stencil;
        let differs = [all || new[0] != was[0], all || new[1] != was[1]];
        let both = differs == [true; 2] && new[0] == new[1];
        let mut n = 0;
        // SAFETY: the caller's.
        unsafe {
            for (i, face) in [Face::FRONT, Face::BACK].into_iter().enumerate() {
                if !differs[i] || (both && i == 1) {
                    continue;
                }
                let f = &new[i];
                let face = if both { Face::FRONT_AND_BACK } else { face };
                d.cmd_set_stencil_op(cb, face, f.fail, f.pass, f.depth_fail, f.compare);
                n += 1;
            }
            if all || read != old_read {
                d.cmd_set_stencil_compare_mask(cb, Face::FRONT_AND_BACK, read);
                n += 1;
            }
            if all || write != old_write {
                d.cmd_set_stencil_write_mask(cb, Face::FRONT_AND_BACK, write);
                n += 1;
            }
        }
        (self.stencil, self.now.stencil) = (true, want.stencil);
        n
    }
}

impl Recorder {
    /// [`Recorder::set_pipeline`] for a graphics pipeline that others share:
    /// true if it is the set one with (maybe) another state, and nothing else
    /// is left to do.
    #[inline]
    pub(super) fn set_shared(&mut self, p: &Pipeline) -> bool {
        let Some(was) = &mut self.st.pipeline[GFX] else {
            return false;
        };
        if was.pipeline != p.pipeline {
            return false;
        }
        debug_assert_eq!((was.layout, was.push_bytes), (p.layout, p.push_bytes));
        let id = p.fixed();
        self.fixed_counts[SHARED] += u64::from(was.fixed() != id);
        *was = *p;
        if self.st.held.lacks(id) {
            self.st.dirty |= D_FIXED;
        }
        true
    }

    /// What is on the command buffer when graphics pipeline `p` replaces the
    /// set one: whether `p` has to be bound.
    #[inline]
    pub(super) fn replaces(&mut self, p: &Pipeline) -> bool {
        if !self.st.pipe_dirty[GFX] {
            self.st.bound = self.st.pipeline[GFX].map_or(vk::Pipeline::null(), |w| w.pipeline);
        }
        if self.st.held.lacks(p.fixed()) {
            self.st.dirty |= D_FIXED;
        }
        // (A baked pipeline is bound at each change, as ever.)
        let bind = p.fixed() == 0 || self.st.bound != p.pipeline;
        self.fixed_counts[BINDS] += u64::from(bind);
        bind
    }
}
