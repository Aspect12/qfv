use super::*;
use crate::descriptor::{create_placed_srv, create_placed_uav, record_words, view};

/// The range kept for a shape is the one its view plans, at any address, found
/// first or again, and when two shapes share a place.
#[test]
fn a_shapes_range_is_the_one_its_view_plans() {
    let slot = [0u32; 8];
    let at = slot.as_ptr() as u64;
    let (mut some, mut none) = (0, 0);
    for i in 0..6000u32 {
        // (More shapes than places, each met again at other addresses.)
        let n = i * 7 % 300;
        let mut resource = [0u32; 14];
        (resource[0], resource[4], resource[6]) = (1, 0x33_0000 + n * 16, 1);
        (resource[7], resource[9], resource[11]) = (0x1_0001, 1, 1);
        let mut desc = [0u32; 16];
        (desc[1], desc[10], desc[11]) = (1, i * 256, i % 7);
        // A view with a stride, a raw one, an empty one, a typed one.
        let uav = n % 5 != 0;
        let (first, count) = if uav { (2, 4) } else { (4, 6) };
        (desc[first], desc[count]) = (n % 11, 64 + n);
        match n % 4 {
            0 => desc[count + 1] = 16,
            1 => (desc[0], desc[8]) = (39, 1),
            2 => desc[count] = 0,
            _ => desc[0] = 28,
        }
        let make = if uav {
            create_placed_uav
        } else {
            create_placed_srv
        };
        make(std::ptr::null(), &resource, &desc, at);
        let want = view(at).map(|v| written_by(&v));
        assert_eq!(
            written(record_words(at)),
            want,
            "{n}: {resource:?} {desc:?}"
        );
        match want.flatten() {
            Some(_) => some += 1,
            None => none += 1,
        }
    }
    assert!(some > 1000 && none > 1000, "{some} {none}");
}

/// A handle's texture and a placed one are keyed as `vkdesc` keys them, and a
/// shader's view is of none.
#[test]
fn a_records_texture_is_the_one_of_its_view() {
    let mut resource = [0u32; 14];
    (resource[0], resource[4], resource[6]) = (3, 64, 64);
    (resource[7], resource[8], resource[9]) = (1 | 1 << 16, 28, 1);
    let mut desc = [0u32; 16];
    (desc[0], desc[1]) = (28, 4);
    // A texture handle (`vk_tex::mips::is_handle`).
    (desc[10], desc[11]) = (5, 1 << 30 | 1);
    let handle = 5 | (1 << 30 | 1) << 32;
    let of = |unordered| View::Placed(unordered, resource, desc);
    assert_eq!(key_of(&of(true)), Some(TexKey::Handle(handle)));
    assert_eq!(key_of(&of(false)), None);
}
