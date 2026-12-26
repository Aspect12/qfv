//! Where the lit rects stand in the window, and the part of them that shows.
//!
//! Rune leaves an instance inside a scroll view at its unscrolled place and
//! tags it with a spatial node; its own shader adds the node's offset, clip
//! and opacity. `rune-light` knows neither nodes nor clips, so both are
//! applied here, to the prims only.

use rune::render::Instance;
use rune_light::{FLAG_OCCLUDER, FLAG_RAISED, Prim};

use super::meet;

/// How many nodes of a chain Rune's shader reads (`eval_spatial`).
const MAX_CHAIN: usize = 4;

/// How far a cut edge stays inside its clip, in device px. `rune-light` also
/// lights the pixels whose centres are 0.5 px outside a rect.
const CUT_INSET: f32 = 0.25;

/// The width of `rune-light`'s rim highlight, in device px.
const RIM: f32 = 2.0;

/// What a prim needs of Rune's `SpatialNode`, a type `rune` does not export.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    /// From the instance's place to the window's, in device px.
    offset: [f32; 2],
    opacity: f32,
    /// In window pixels.
    clip: [f32; 4],
    /// An ancestor whose clip applies as well; 0 for none.
    parent: usize,
}

/// The nodes of what `rt` last painted, by an instance's `spatial_id`.
pub fn nodes<S: 'static>(rt: &rune::Runtime<S>) -> Vec<Node> {
    rt.spatial_nodes()
        .iter()
        .map(|n| Node {
            offset: n.offset,
            opacity: n.opacity,
            clip: n.clip,
            parent: ((n.meta >> 8) & 0xFF) as usize,
        })
        .collect()
}

/// `ins` as the window shows it: moved and faded by its spatial node, with
/// its clip in window pixels. Not for Rune's renderer, which does this itself.
pub fn in_window(ins: &Instance, nodes: &[Node]) -> Instance {
    let mut out = *ins;
    let mut id = usize::from(ins.spatial_id());
    let Some(node) = nodes.get(id).filter(|_| id != 0) else {
        return out;
    };
    let [dx, dy] = node.offset;
    out.rect[0] += dx;
    out.rect[1] += dy;
    let c = ins.clip;
    out.clip = [c[0] + dx, c[1] + dy, c[2] + dx, c[3] + dy];
    // Offset and opacity are already those of the whole chain. The clip is
    // too, except where a node names an ancestor that also applies.
    out.scale_opacity(node.opacity);
    for _ in 0..MAX_CHAIN {
        let Some(node) = nodes.get(id) else { break };
        out.clip = meet(out.clip, node.clip);
        id = node.parent;
        if id == 0 {
            break;
        }
    }
    out
}

/// Adds the part of `p` inside `clip` (`[x0, y0, x1, y1]`) to `out`; nothing
/// when no part shows.
pub fn push_clipped(out: &mut Vec<Prim>, p: Prim, clip: [f32; 4]) {
    if !p.rect.iter().all(|v| v.is_finite()) {
        return;
    }
    let [x, y, w, h] = p.rect;
    let edges = [x, y, x + w, y + h];
    let mut shown = meet(edges, clip);
    let cut = [
        shown[0] > edges[0],
        shown[1] > edges[1],
        shown[2] < edges[2],
        shown[3] < edges[3],
    ];
    for (k, inset) in [CUT_INSET, CUT_INSET, -CUT_INSET, -CUT_INSET]
        .into_iter()
        .enumerate()
    {
        if cut[k] {
            shown[k] += inset;
        }
    }
    let [x0, y0, x1, y1] = shown;
    let (sw, sh) = (x1 - x0, y1 - y0);
    if sw <= 0.0 || sh <= 0.0 {
        return;
    }
    if cut == [false; 4] {
        out.push(p);
        return;
    }

    // A cut takes as much off the corners beside it, so a rounded corner
    // turns square as it leaves the view. Negative radii are Rune's
    // continuous corners.
    let off = [x0 - x, y0 - y, x + w - x1, y + h - y1];
    let mut q = p;
    q.rect = [x0, y0, sw, sh];
    // Top left, top right, bottom right, bottom left.
    for (r, (a, b)) in q.radii.iter_mut().zip([(0, 1), (2, 1), (2, 3), (0, 3)]) {
        let len = r.abs().min(w.min(h) * 0.5) - off[a].max(off[b]);
        *r = len.max(0.0).copysign(*r);
    }
    out.push(q);

    // The surface goes on past a cut edge, so there is no bevel or rim there:
    // a flat strip covers them, up to where the edges beside it start.
    let flags = q.flags();
    if flags & (FLAG_OCCLUDER | FLAG_RAISED) == 0 {
        return;
    }
    let depth = q.z[2].max(RIM).ceil();
    let ends = |side: usize, corners: [usize; 2]| {
        if cut[side] {
            0.0
        } else {
            corners
                .into_iter()
                .fold(depth, |d, c| d.max(q.radii[c].abs()))
        }
    };
    let (l, t) = (ends(0, [0, 3]), ends(1, [0, 1]));
    let (r, b) = (ends(2, [1, 2]), ends(3, [2, 3]));
    // Half way at most when the edge opposite keeps its own.
    let across =
        |size: f32, opposite: usize| depth.min(size * if cut[opposite] { 1.0 } else { 0.5 });
    let (dx, dy) = (across(sw, 0), across(sh, 1));
    let (dx0, dy0) = (across(sw, 2), across(sh, 3));
    let strips = [
        [x0, y0 + t, dx0, sh - t - b],
        [x0 + l, y0, sw - l - r, dy0],
        [x1 - dx, y0 + t, dx, sh - t - b],
        [x0 + l, y1 - dy, sw - l - r, dy],
    ];
    for (rect, _) in strips
        .into_iter()
        .zip(cut)
        .filter(|(r, cut)| *cut && r[2] > 0.0 && r[3] > 0.0)
    {
        let mut strip = q;
        strip.rect = rect;
        strip.radii = [0.0; 4];
        strip.z = [q.z[0], q.z[1], 0.0, 0.0];
        strip.mat[2] = (flags & !(FLAG_OCCLUDER | FLAG_RAISED)) as f32;
        out.push(strip);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rune::render::NO_CLIP;

    const VIEW: [f32; 4] = [0.0, 60.0, 400.0, 500.0];

    fn card(y: f32) -> Prim {
        Prim::rect(20.0, y, 300.0, 100.0)
            .radius(12.0)
            .raised(2.5)
            .bevel(3.2, 0.7)
    }

    fn clipped(p: Prim, clip: [f32; 4]) -> Vec<Prim> {
        let mut out = Vec::new();
        push_clipped(&mut out, p, clip);
        out
    }

    fn inside(p: &Prim, c: [f32; 4]) -> bool {
        let [x, y, w, h] = p.rect;
        x >= c[0] && y >= c[1] && x + w <= c[2] && y + h <= c[3]
    }

    #[test]
    fn a_rect_in_view_is_untouched_and_one_out_of_view_is_gone() {
        assert_eq!(clipped(card(80.0), VIEW), [card(80.0)]);
        assert_eq!(clipped(card(-300.0), NO_CLIP), [card(-300.0)]);
        for y in [-300.0, -40.0, 500.0, 900.0] {
            assert!(clipped(card(y), VIEW).is_empty(), "{y}");
        }
        assert!(clipped(card(f32::NAN), VIEW).is_empty());
        // A clip with nothing in it.
        assert!(clipped(card(80.0), [50.0, 90.0, 50.0, 80.0]).is_empty());
    }

    #[test]
    fn a_cut_edge_ends_at_the_clip_without_a_bevel() {
        for (y, top) in [(20.0, true), (450.0, false)] {
            let out = clipped(card(y), VIEW);
            assert_eq!(out.len(), 2, "the card and one strip");
            assert!(out.iter().all(|p| inside(p, VIEW)), "{out:?}");
            let (card, strip) = (&out[0], &out[1]);
            // The corners in view stay round, those cut off are square.
            let square = [0.0, 0.0, 12.0, 12.0];
            let round = [12.0, 12.0, 0.0, 0.0];
            assert_eq!(card.radii, if top { square } else { round });
            // The strip lies along the cut edge at the card's own height.
            assert_eq!(strip.flags() & (FLAG_OCCLUDER | FLAG_RAISED), 0);
            assert_eq!(strip.z, [card.z[0], card.z[1], 0.0, 0.0]);
            if top {
                assert_eq!(strip.rect[1], card.rect[1]);
            } else {
                let end = |p: &Prim| p.rect[1] + p.rect[3];
                assert_eq!(end(strip), end(card));
            }
        }
    }

    #[test]
    fn a_corner_turns_square_as_it_is_cut() {
        // 5 px of the card are above the view.
        let out = clipped(card(55.0), VIEW);
        let r = 12.0 - 5.0 - CUT_INSET;
        assert_eq!(out[0].radii, [r, r, 12.0, 12.0]);
        // A capsule's radius counts as half its height, and the sign stays.
        let bar = Prim::rect(20.0, 55.0, 300.0, 20.0).radius(-999.0);
        let r = -(10.0 - 5.0 - CUT_INSET);
        assert_eq!(clipped(bar, VIEW)[0].radii, [r, r, -10.0, -10.0]);
    }

    #[test]
    fn a_node_moves_fades_and_clips_with_its_ancestors() {
        let at = |id: u16| {
            Instance {
                rect: [20.0, 300.0, 100.0, 40.0],
                fill: [0.4, 0.2, 0.1, 0.8],
                clip: [0.0, 290.0, 90.0, 400.0],
                ..bytemuck::Zeroable::zeroed()
            }
            .with_spatial_id(id)
        };
        let still = Node {
            offset: [0.0; 2],
            opacity: 1.0,
            clip: NO_CLIP,
            parent: 0,
        };
        let nodes = [
            still,
            Node {
                clip: [30.0, 0.0, 1000.0, 1000.0],
                ..still
            },
            Node {
                offset: [5.0, -200.0],
                opacity: 0.5,
                clip: [0.0, 95.0, 1000.0, 1000.0],
                parent: 1,
            },
        ];
        let out = in_window(&at(0), &nodes);
        assert_eq!((out.rect, out.clip), (at(0).rect, at(0).clip));
        let out = in_window(&at(2), &nodes);
        assert_eq!(out.rect, [25.0, 100.0, 100.0, 40.0]);
        assert_eq!(out.clip, [30.0, 95.0, 95.0, 200.0]);
        assert_eq!(out.fill, [0.2, 0.1, 0.05, 0.4]);
    }
}
