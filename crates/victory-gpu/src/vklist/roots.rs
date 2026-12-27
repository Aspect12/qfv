//! The title's root array of one bind point, changed by its root calls; a
//! call that sets what is already there marks nothing.

use super::*;

/// Sets `roots[slot]`, growing the array.
fn set_root(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The most root-constant buffers a list keeps for reuse (T2.7).
pub(super) const SPARE_CONSTANTS: usize = 64;

/// Keeps `v` for a later `set_constants` (up to [`SPARE_CONSTANTS`]).
pub(super) fn keep_spare(spare: &mut Vec<Vec<u32>>, v: Vec<u32>) {
    if spare.len() < SPARE_CONSTANTS && v.capacity() != 0 {
        spare.push(v);
    }
}

/// One bind point's roots as a root call changes them (T2.7): the array,
/// its generation (`Side::roots_gen`), its [`BindMemo`], and the list's
/// spare constant buffers.
pub(crate) struct RootsMut<'a> {
    pub(crate) roots: &'a mut Vec<Root>,
    pub(crate) generation: &'a mut u64,
    pub(crate) memo: &'a mut BindMemo,
    pub(crate) spare: &'a mut Vec<Vec<u32>>,
}

/// Sets a table or view root. With `same_skips` ([`bind_memo_on`]) one
/// equal to what the slot holds changes nothing (the generation stays, so
/// the next draw's bind may be skipped whole); constants it replaces give
/// their buffer to `spare`.
pub(crate) fn put_root(r: RootsMut<'_>, slot: u32, root: Root, same_skips: bool) {
    match (r.roots.get_mut(slot as usize), &root) {
        // A root of the kind it was, as nearly all are: in its place.
        (Some(Root::Table(old)), Root::Table(new)) | (Some(Root::View(old)), Root::View(new)) => {
            if same_skips && old == new {
                return;
            }
            *old = *new;
        }
        (Some(Root::None), Root::None) if same_skips => return,
        (Some(old), _) => {
            if let Root::Constants(v) = std::mem::replace(old, root) {
                keep_spare(r.spare, v);
            }
        }
        (None, _) => set_root(r.roots, slot, root),
    }
    *r.generation = r.generation.wrapping_add(1);
    r.memo.set(slot);
}

/// Sets `values` at dword `offset` of root constants `slot` (a slot of
/// another kind becomes constants, zeros before `offset`). With
/// `same_skips`, the words it holds already change nothing. A slot that
/// becomes constants takes a spare buffer (no allocation once the list has
/// run a while: uProf 1777's `mi_malloc_aligned`).
pub(crate) fn put_constants(
    r: RootsMut<'_>,
    slot: u32,
    values: &[u32],
    offset: u32,
    same_skips: bool,
) {
    let s = slot as usize;
    let start = offset as usize;
    let end = start + values.len();
    if let Some(Root::Constants(c)) = r.roots.get_mut(s)
        && let Some(held) = c.get_mut(start..end)
    {
        // Compared and set in one go, a word at a time: there are few, and their
        // number is the title's (`memcmp` and `memcpy` were two calls).
        let mut differ = 0;
        for (held, &v) in held.iter_mut().zip(values) {
            differ |= *held ^ v;
            *held = v;
        }
        if differ != 0 || !same_skips {
            *r.generation = r.generation.wrapping_add(1);
            r.memo.set(slot);
        }
        return;
    }
    *r.generation = r.generation.wrapping_add(1);
    r.memo.set(slot);
    if !matches!(r.roots.get(s), Some(Root::Constants(_))) {
        let mut v = r.spare.pop().unwrap_or_default();
        v.clear();
        set_root(r.roots, slot, Root::Constants(v));
    }
    if let Root::Constants(c) = &mut r.roots[s] {
        if c.len() < end {
            c.resize(end, 0);
        }
        c[start..end].copy_from_slice(values);
    }
}
