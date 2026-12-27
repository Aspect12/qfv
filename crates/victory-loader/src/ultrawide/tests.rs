use super::*;

const ALL: Parts = Parts {
    ui: true,
    prompts: true,
    loading_art: true,
    safe_zone: Some(0.75),
};
/// Where our code and data lie in these tests: past the title's image.
const CODE: i64 = 0xb080000;
const STATE: i64 = CODE - DATA_LEN as i64;

const WIDE: [(u32, u32); 9] = [
    (3440, 1440),
    (5120, 1440),
    (2560, 1080),
    (3840, 1600),
    (5120, 2160),
    (3840, 1080),
    (7680, 2160),
    (2560, 1600),
    (1280, 1024),
];

fn made(out: (u32, u32), series_s: bool) -> (Asm, Vec<Group>) {
    let mut a = Asm::new(CODE);
    let g = groups(&mut a, STATE, out, series_s, ALL);
    (a, g)
}

fn names(g: &[Group]) -> Vec<&'static str> {
    g.iter().map(|g| g.name).collect()
}

#[test]
fn sizes_parse() {
    for (s, size) in [
        ("3440x1440", (3440, 1440)),
        (" 5120X1440 ", (5120, 1440)),
        ("2560x1600", (2560, 1600)),
        ("1280x1024", (1280, 1024)),
        // 16:9 without a mode of the title's.
        ("1600x900", (1600, 900)),
        ("3200x1800", (3200, 1800)),
    ] {
        assert_eq!(parse_size(s), Some(size), "{s}");
    }
    for s in [
        "",
        "wide",
        "3440",
        "3440x",
        "x1440",
        "3441x1440",
        "3440x1441",
        "1200x720",
        "7682x1440",
        "3440x600",
        "9000x1440",
        "6000x1000",
        "1000x1000x1",
        "-3440x1440",
    ] {
        assert_eq!(parse_size(s), None, "{s}");
    }
    assert!(is_sixteen_nine((1366, 768)) && is_sixteen_nine((2194, 1234)));
    assert!(WIDE.into_iter().all(|s| !is_sixteen_nine(s)));
}

#[test]
fn the_scene_stays_inside_the_titles_memory() {
    for size in WIDE {
        let cap = scene_cap(size);
        assert!(cap > 0.0 && cap <= 1.0, "{size:?} {cap}");
        for scale in [cap, capped(size, STOCK_SCALE)] {
            let (w, h) = (size.0 as f32 * scale, size.1 as f32 * scale);
            assert!(w as u32 <= SCENE_MAX.0 && h as u32 <= SCENE_MAX.1);
        }
    }
    assert_eq!(capped((3440, 1440), STOCK_SCALE), STOCK_SCALE);
    assert_eq!(scene_cap((2560, 1080)), 1.0);
    assert_eq!(scene_cap((5120, 1440)), 0.5);
    assert!(full_size_fits((2560, 1440)) && !full_size_fits((3440, 1440)));
}

#[test]
fn a_larger_scene_needs_the_grown_pools() {
    const FOUR_K: (u32, u32) = (3840, 2160);
    // The stock 2/3, also as 0.67, is no larger scene; 0.75 is.
    assert!(!larger_scene(scene_size(FOUR_K, STOCK_SCALE)));
    assert!(!larger_scene(scene_size(FOUR_K, 0.67)));
    assert!(larger_scene(scene_size(FOUR_K, 0.75)));
    assert!(larger_scene((3440, 1440)));
    for (size, scale) in [(FOUR_K, 1.0), (FOUR_K, 0.75), ((3440, 1440), 1.0)] {
        assert_eq!(asked_scale(size, scale, true), scale);
        let kept = asked_scale(size, scale, false);
        assert!(!larger_scene(scene_size(size, kept)), "{size:?} {kept}");
    }
    assert_eq!(asked_scale(FOUR_K, 0.67, false), 0.67);
    assert_eq!(asked_scale((2560, 1440), 1.0, false), 1.0);
    // Past 4K's pixels the grown heap is not large enough either.
    assert!(at_most_4k(FOUR_K) && at_most_4k((5120, 1440)));
    assert!(!at_most_4k((5120, 2160)));
}

#[test]
fn dlss_scales() {
    const FOUR_K: (u32, u32) = (3840, 2160);
    // DLAA: full size with room for it, else Quality.
    assert_eq!(dlss_scale(FOUR_K, 0, 1.0, true), (0, 1.0));
    assert_eq!(dlss_scale(FOUR_K, 0, 1.0, false), (1, STOCK_SCALE));
    assert_eq!(dlss_scale((2560, 1440), 0, 1.0, false), (0, 1.0));
    // The other modes never ask for more memory.
    for large in [false, true] {
        assert_eq!(dlss_scale(FOUR_K, 1, STOCK_SCALE, large), (1, STOCK_SCALE));
        assert_eq!(dlss_scale((3440, 1440), 1, STOCK_SCALE, large).0, 1);
        assert_eq!(dlss_scale((5120, 1440), 1, STOCK_SCALE, large), (2, 0.5));
    }
    assert_eq!(dlss_scale((5120, 1440), 0, 1.0, false), (2, 0.5));
}

#[test]
fn the_interface_is_at_least_4k_in_the_outputs_shape() {
    for (out, ui) in [
        ((3840, 2160), (3840, 2160)),
        ((2560, 1440), (3840, 2160)),
        ((1920, 1080), (3840, 2160)),
        ((1280, 720), (3840, 2160)),
        ((7680, 4320), (7680, 4320)),
        ((3440, 1440), (5160, 2160)),
        ((5120, 1440), (7680, 2160)),
        ((2560, 1080), (5120, 2160)),
        ((3840, 1600), (5184, 2160)),
        // Narrower than 16:9: the width decides.
        ((2560, 1600), (3840, 2400)),
        // As large already, but not 16:9.
        ((5120, 2160), (5172, 2182)),
    ] {
        assert_eq!(ui_size(out), ui, "{out:?}");
    }
    for out in WIDE {
        let (w, h) = ui_size(out);
        assert!(w >= 3840 && h >= 2160 && w % 2 == 0 && h % 2 == 0);
        let shape = f64::from(w) / f64::from(h) / (f64::from(out.0) / f64::from(out.1));
        assert!((shape - 1.0).abs() < 2e-3, "{out:?} {w}x{h}");
    }
}

#[test]
fn each_output_gets_the_groups_it_needs() {
    let wide = [
        "display modes",
        "interface",
        "camera",
        "button prompts",
        "loading art",
        "safe zone",
    ];
    for s in [false, true] {
        assert_eq!(names(&made((3440, 1440), s).1), wide);
    }
    // The title's own sizes: stock at 4K on both, and at every one on
    // Series S, whose plane is 4K whatever the output.
    assert!(made((3840, 2160), false).1.is_empty());
    for out in MODES {
        assert!(made(out, true).1.is_empty(), "{out:?}");
        if out != UI_AUTHORED {
            assert_eq!(names(&made(out, false).1), ["interface"], "{out:?}");
        }
    }
    assert_eq!(
        names(&made((3200, 1800), false).1),
        ["display modes", "interface"]
    );
}

#[test]
fn the_groups_are_well_formed() {
    for out in WIDE.into_iter().chain(MODES).chain([(3200, 1800)]) {
        for series_s in [false, true] {
            let (a, g) = made(out, series_s);
            assert!(a.c.len() <= CODE_LEN, "{out:?}: {:#x}", a.c.len());
            let mut spans: Vec<_> = g
                .iter()
                .flat_map(|g| &g.edits)
                .inspect(|e| assert!(e.new.len() <= e.len(), "{:#x}", e.at))
                .map(|e| (e.at, e.at + e.len()))
                .collect();
            spans.sort_unstable();
            for p in spans.windows(2) {
                assert!(p[0].1 <= p[1].0, "places overlap: {p:x?}");
            }
        }
    }
}

#[test]
fn the_mode_table_offers_the_size() {
    // Larger ones and the last give way, smaller ones stay.
    let at = |g: &Group| g.edits.iter().map(|e| e.at).collect::<Vec<_>>();
    let g = mode_table((3440, 1440));
    assert_eq!(at(&g), [0x615c100]);
    assert_eq!(at(&mode_table((2560, 1080))), [0x615c0f0, 0x615c100]);
    assert_eq!(at(&mode_table((7680, 2160))), [0x615c100]);
    let w = |i: usize| u32::from_le_bytes(g.edits[0].new[i * 4..i * 4 + 4].try_into().unwrap());
    assert_eq!([w(0), w(1), w(2), w(3)], [3440, 1440, 60, 1]);
}

#[test]
fn the_safe_zone_reaches_a_16_9_hud() {
    let floor = safe_zone_floor((5120, 1440), None).unwrap();
    assert!((floor - 0.5).abs() < 1e-6);
    // Narrower than 16:9: the title's own.
    assert_eq!(safe_zone_floor((2560, 1600), None), None);
    assert_eq!(safe_zone_floor((5120, 1440), Some("0")), None);
    assert_eq!(safe_zone_floor((5120, 1440), Some("0.8")), Some(0.8));
    // Out of range: as without it.
    assert_eq!(safe_zone_floor((5120, 1440), Some("7")), Some(floor));
}

/// Every place of every group holds the stock bytes in the title's own file.
/// `VICTORY_TITLE_EXE=<the title's exe>`; nothing without it.
#[test]
fn every_place_is_stock_in_the_titles_file() {
    let Some(image) = crate::output_memory::tests::title_image() else {
        return;
    };
    let mut places = std::collections::BTreeSet::new();
    for out in WIDE.into_iter().chain(MODES).chain([(3200, 1800)]) {
        for series_s in [false, true] {
            for g in made(out, series_s).1 {
                for e in &g.edits {
                    assert!(e.stock(&image), "{out:?} {}: {:#x}", g.name, e.at);
                    places.insert(e.at);
                }
            }
        }
    }
    println!("{} places checked", places.len());
    // The shapes the title knows, which decide the table entry a camera gets.
    for (i, k) in ui::KNOWN_ASPECTS.iter().enumerate() {
        let at = 0x654fc80 + 4 * i;
        let v = f32::from_le_bytes(image[at..at + 4].try_into().unwrap());
        assert!((v - k).abs() < 1e-6, "aspect {i}: {v}");
    }
}
