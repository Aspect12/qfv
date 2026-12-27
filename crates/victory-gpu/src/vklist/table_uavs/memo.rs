//! What a placed view's record names, kept by each thread.
//!
//! Every dispatch walks the unordered views in its tables, twice: for the
//! textures it writes and for the buffers. Nearly all are of placed memory, and
//! for each one the walk copied the view out of the table of shapes (120 bytes),
//! read its fields again and, for a texture, looked its resource up by all of its
//! description. But that is the same every time:
//! - A record holds a placed view whole: its address and the number of its shape,
//!   which never changes. The range a buffer's view covers begins at a distance
//!   from the address that the shape alone gives ([`written`]).
//! - The resource of a placed texture is made once and kept for the run, and a
//!   handle's key is the handle ([`texture`]). The texture itself is asked for each
//!   time: it comes and goes.
//!
//! `VICTORY_VK_TABLE_UAV_MEMO` (on; `=0`: every view is read anew, as before).

use std::cell::Cell;

use super::written_by;
use crate::descriptor::{View, placed_parts, record_key, view_of_words};
use crate::vk_tex::TexKey;

#[inline]
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_VK_TABLE_UAV_MEMO", on)
}

const SHAPES: usize = 128;
const TEXTURES: usize = 256;

/// A shape's number + 1 (0: empty), and the distance and length of what a program
/// writes through its views (length 0: nothing).
type Shape = (u32, u64, u64);

std::thread_local! {
    static BY_SHAPE: [Cell<Shape>; SHAPES] = const { [const { Cell::new((0, 0, 0)) }; SHAPES] };
    /// By the record's key (never 0: its kind is in it).
    static BY_RECORD: [Cell<(u64, TexKey)>; TEXTURES] =
        const { [const { Cell::new((0, TexKey::Handle(0))) }; TEXTURES] };
}

/// The range that a program writes through the placed buffer view of record
/// `words` (`Some(None)`: none), or `None` for a record of no view.
#[inline]
pub(super) fn written(words: [u32; 3]) -> Option<Option<(u64, u64)>> {
    let (address, shape) = placed_parts(words);
    // (Shape numbers have 22 bits.)
    let tag = shape as u32 + 1;
    BY_SHAPE.with(|all| {
        let slot = &all[shape as usize % SHAPES];
        let (held, distance, len) = slot.get();
        if held == tag {
            return Some((len != 0).then(|| (address.wrapping_add(distance), len)));
        }
        let found = written_by(&view_of_words(words)?);
        let (distance, len) = found.map_or((0, 0), |(at, len)| (at.wrapping_sub(address), len));
        slot.set((tag, distance, len));
        Some(found)
    })
}

/// The key of the texture that the placed texture view of record `words` names, if
/// it is an unordered access view: `vkdesc::texture_of`'s.
#[inline]
pub(super) fn texture(words: [u32; 3]) -> Option<TexKey> {
    let key = record_key(words);
    BY_RECORD.with(|all| {
        let slot = &all[(key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize % TEXTURES];
        let (held, texture) = slot.get();
        if held == key {
            return Some(texture);
        }
        let texture = key_of(&view_of_words(words)?)?;
        slot.set((key, texture));
        Some(texture)
    })
}

fn key_of(view: &View) -> Option<TexKey> {
    use crate::vk_tex::mips::is_handle;
    let View::Placed(true, resource, desc) = view else {
        return None;
    };
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if is_handle(address) {
        return Some(TexKey::Handle(address));
    }
    let placed = crate::resource::texture_at(address, resource)?;
    let (data, _) = crate::resource::texture_memory(placed)?;
    let at = data as u64;
    Some(if is_handle(at) {
        TexKey::Handle(at)
    } else {
        TexKey::Resource(placed as usize)
    })
}

#[cfg(test)]
mod tests;
