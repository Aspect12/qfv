//! Output sizes the title was not laid out for: other shapes (21:9, 32:9,
//! 16:10, ... `VICTORY_OUTPUT=3440x1440`), 16:9 ones it has no mode for, and
//! on Series X its own ones below 4K, where its interface came out 1.5 or 2
//! times too large. `VICTORY_ULTRAWIDE=0` (or `off`) turns all of it off, and
//! a size the title has no mode for is then refused.
//!
//! What the title does (game_scarlett_master.exe 1.0.2.1, image offsets), and
//! what is changed here:
//!
//! - **Display mode table** (+0x615c0c0): the title looks its output up in it.
//!   Every entry with at least as many pixels as a size it does not list, and
//!   the last, becomes that size. The output itself is
//!   [`crate::resolution::OUTPUT`]'s patch, the memory for it
//!   [`crate::output_memory`]'s.
//! - **Interface** ([`ui::interface`]): it is authored for 3840x2160 and laid
//!   out in the size kept at +0x92d7924, on Series X the output's. It gets
//!   [`ui_size`] instead, at least 3840x2160 in the output's shape, and is
//!   drawn back over the output. The pause map, its cursor and the pause
//!   submenus follow. Series S lays it out for 3840x2160 in a plane of its
//!   own whatever the output: only another shape changes anything there.
//! - **Cameras** ([`ui::camera`]): the picture is Hor+, the vertical field of
//!   view the title's own.
//! - **Button prompts, loading art, the safe zone's floor**: [`ui::prompts`],
//!   [`ui::loading_art`], [`ui::safe_zone`].
//! - **Scene size.** The title's memory is laid out for a scene of at most
//!   2560x1440 (Series X: 2/3 of 3840x2160). [`scene_cap`] keeps every scale
//!   (the title's own, FidelityFX's, DLSS's) inside it, unless a larger one was
//!   asked for and [`crate::output_memory`] made room ([`large_pools_fit`]).
//!
//! Every place is compared with the stock bytes first and a group of places is
//! written all or not at all; another build of the title is left alone, said
//! so. The patches are ported from VI-Ultrawide (MIT; notice in [`ui`]).

mod asm;
mod ui;

use crate::resolution::MODES;
use asm::Asm;

/// The widest and narrowest shapes taken (width / height): 4:5 beyond 32:9 on
/// one side is no monitor, 5:4 on the other is no widescreen.
const MIN_ASPECT: f64 = 1.25;
const MAX_ASPECT: f64 = 4.0;
/// A size within this of 16:9 is 16:9 (1.7778 +- 0.02: 1366x768, 2194x1234).
const SIXTEEN_NINE_TOLERANCE: f64 = 0.02;
/// The sizes taken.
const WIDTHS: std::ops::RangeInclusive<u32> = 1280..=7680;
const HEIGHTS: std::ops::RangeInclusive<u32> = 720..=4320;

/// The scene the title's memory is laid out for (Series X): no scene wider or
/// taller than this.
pub const SCENE_MAX: (u32, u32) = (2560, 1440);
/// The title's own render scale, 2/3, which the stock image sets.
pub const STOCK_SCALE: f32 = 2.0 / 3.0;
/// The size the title's interface is authored for.
pub const UI_AUTHORED: (u32, u32) = (3840, 2160);
/// The largest side of a texture.
const TEXTURE_MAX: f64 = 16384.0;

/// Whether a switch's value turns it off.
fn says_off(v: &str) -> bool {
    matches!(
        v.trim().to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "no"
    )
}

/// `VICTORY_ULTRAWIDE=0` (or `off`): none of this.
pub fn enabled() -> bool {
    !std::env::var("VICTORY_ULTRAWIDE").is_ok_and(|v| says_off(&v))
}

/// `VICTORY_ULTRAWIDE_<part>=0`: that part left stock.
fn part_enabled(part: &str) -> bool {
    !std::env::var(format!("VICTORY_ULTRAWIDE_{part}")).is_ok_and(|v| says_off(&v))
}

/// Whether `w`x`h` is 16:9, or sold as such.
pub fn is_sixteen_nine((w, h): (u32, u32)) -> bool {
    h != 0 && (f64::from(w) / f64::from(h) - 16.0 / 9.0).abs() <= SIXTEEN_NINE_TOLERANCE
}

/// `WxH` as an output size: both even, 1280..=7680 by 720..=4320, no shape
/// past 5:4 or 4:1. `None` for anything else, and always with
/// `VICTORY_ULTRAWIDE=0`.
pub fn parse(spec: &str) -> Option<(u32, u32)> {
    if !enabled() {
        return None;
    }
    parse_size(spec)
}

/// [`parse`] without the switch.
pub fn parse_size(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let (w, h): (u32, u32) = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    let taken = WIDTHS.contains(&w)
        && HEIGHTS.contains(&h)
        && w % 2 == 0
        && h % 2 == 0
        && (MIN_ASPECT..=MAX_ASPECT).contains(&(f64::from(w) / f64::from(h)));
    taken.then_some((w, h))
}

/// The largest scale of the output the title's memory takes: the scene
/// (`size * scale`, truncated by the title) stays inside [`SCENE_MAX`], and
/// is never above the output. 1.0 for a size that already fits (2560x1080),
/// 0.744 at 3440x1440 (the stock 2/3 is under it), 0.5 at 5120x1440.
pub fn scene_cap((w, h): (u32, u32)) -> f32 {
    let fit = |max: u32, v: u32| if v == 0 { 1.0 } else { max as f32 / v as f32 };
    fit(SCENE_MAX.0, w).min(fit(SCENE_MAX.1, h)).min(1.0)
}

/// `scale` kept inside [`scene_cap`] of `size`.
pub fn capped(size: (u32, u32), scale: f32) -> f32 {
    scale.min(scene_cap(size))
}

/// Whether a scene is larger than the title's own memory takes. 1% over is
/// not: a scale of 0.67 stands for the stock 2/3.
pub fn larger_scene((w, h): (u32, u32)) -> bool {
    w > SCENE_MAX.0 + SCENE_MAX.0 / 100 || h > SCENE_MAX.1 + SCENE_MAX.1 / 100
}

/// The scene the title makes of an output of `size` at `scale` (truncated, as
/// it does).
pub fn scene_size((w, h): (u32, u32), scale: f32) -> (u32, u32) {
    ((w as f32 * scale) as u32, (h as f32 * scale) as u32)
}

/// Whether a scene of the output's full size (DLAA) fits the title's own
/// memory at `size`.
pub fn full_size_fits(size: (u32, u32)) -> bool {
    !larger_scene(size)
}

/// Whether the grown pools ([`crate::output_memory`]) take a full-size scene
/// at `size`: an output of no more pixels than 3840x2160, and
/// `VICTORY_LARGE_RENDER_POOLS` not `0`.
pub fn large_pools_fit(size: (u32, u32)) -> bool {
    at_most_4k(size) && !std::env::var("VICTORY_LARGE_RENDER_POOLS").is_ok_and(|v| says_off(&v))
}

fn at_most_4k((w, h): (u32, u32)) -> bool {
    u64::from(w) * u64::from(h) <= u64::from(UI_AUTHORED.0) * u64::from(UI_AUTHORED.1)
}

/// The scale for an `asked` one at `size`: itself where the title's memory
/// takes its scene or `large` (the pools are grown, or will be), else
/// [`scene_cap`].
pub fn asked_scale(size: (u32, u32), asked: f32, large: bool) -> f32 {
    if large || !larger_scene(scene_size(size, asked)) {
        asked
    } else {
        capped(size, asked)
    }
}

/// DLSS's FidelityFX quality mode and scene scale at an output of `size`. A
/// full-size scene (DLAA) stays one with `large` ([`asked_scale`]); without,
/// it is Quality's where it is too large. Any other scale above what the
/// title's memory takes (wide outputs) is lowered: the mode becomes at least Balanced's, so that the scale
/// written is the one the title loads (its Quality mode loads the stock 2/3
/// constant, which is shared with other code and never written). Anything
/// else comes back as it was.
pub fn dlss_scale(size: (u32, u32), ffx_mode: u8, scale: f32, large: bool) -> (u8, f32) {
    let full = scale >= 1.0;
    if !larger_scene(scene_size(size, scale)) || full && large {
        return (ffx_mode, scale);
    }
    let (ffx_mode, scale) = if full {
        (crate::resolution::FFX_QUALITY, STOCK_SCALE)
    } else {
        (ffx_mode, scale)
    };
    let cap = asked_scale(size, scale, false);
    if cap < scale {
        (ffx_mode.max(2), cap)
    } else {
        (ffx_mode, scale)
    }
}

/// The size the interface is laid out in for an output: as large as
/// [`UI_AUTHORED`] both ways, in the output's shape, both sides even. An
/// output that large already keeps its own size, but for one that is not
/// 16:9: there the pause map's cursor only stays centred with the interface
/// scaled, so it is laid out 1% larger (VI-Ultrawide #19).
pub fn ui_size((w, h): (u32, u32)) -> (u32, u32) {
    let (fw, fh) = (f64::from(w), f64::from(h));
    let mut k = (f64::from(UI_AUTHORED.1) / fh)
        .max(f64::from(UI_AUTHORED.0) / fw)
        .max(1.0);
    if k - 1.0 <= 1e-3 {
        if is_sixteen_nine((w, h)) {
            return (w, h);
        }
        k = 1.01;
    }
    let k = k.min(TEXTURE_MAX / fw.max(fh));
    let even = |v: f64| ((v / 2.0).round() as u32) * 2;
    (even(fw * k), even(fh * k))
}

/// The size of the Series S interface plane at `out`.
pub fn plane_size(out: (u32, u32)) -> (u32, u32) {
    if enabled() && part_enabled("UI") {
        ui_size(out)
    } else {
        UI_AUTHORED
    }
}

/// How far down the safe zone setting goes sideways at `out`: to where the
/// HUD of a wide output spans a 16:9 one, or `VICTORY_ULTRAWIDE_SAFE_ZONE`
/// (0.1 to 0.93). `None`: the title's own floor.
fn safe_zone_floor(out: (u32, u32), asked: Option<&str>) -> Option<f64> {
    if asked.is_some_and(says_off) {
        return None;
    }
    let shape = 16.0 / 9.0 * f64::from(out.1) / f64::from(out.0);
    let floor = asked
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| (0.1..=ui::SAFE_ZONE_FLOOR).contains(v))
        .unwrap_or(shape);
    (floor < ui::SAFE_ZONE_FLOOR).then_some(floor)
}

/// The bytes a place must hold before it is written.
enum Old {
    Bytes(Vec<u8>),
    /// A longer place: its length and BLAKE3.
    Blake3(usize, &'static str),
}

/// One place to write. `new` is at most as long as what is compared.
struct Edit {
    at: usize,
    old: Old,
    new: Vec<u8>,
}

impl Edit {
    fn len(&self) -> usize {
        match &self.old {
            Old::Bytes(b) => b.len(),
            Old::Blake3(len, _) => *len,
        }
    }

    /// Whether the image holds the stock bytes here.
    fn stock(&self, image: &[u8]) -> bool {
        let there = image.get(self.at..self.at + self.len());
        there.is_some_and(|there| match &self.old {
            Old::Bytes(b) => there == b,
            Old::Blake3(_, hash) => blake3::hash(there).to_hex().as_str() == *hash,
        })
    }
}

/// Places written all or not at all.
struct Group {
    name: &'static str,
    edits: Vec<Edit>,
}

/// The output and the size its interface is laid out in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    out: (u32, u32),
    ui: (u32, u32),
}

/// The display mode table: every entry at least as large as `out`, and the
/// last, made `out` at 60 Hz.
fn mode_table(out: (u32, u32)) -> Group {
    const TABLE: usize = 0x615c0c0;
    let entry = |(w, h): (u32, u32)| {
        [w, h, 60, 1]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<u8>>()
    };
    let area = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
    Group {
        name: "display modes",
        edits: MODES
            .into_iter()
            .enumerate()
            .filter(|&(i, m)| i + 1 == MODES.len() || area(m) >= area(out))
            .map(|(i, m)| Edit {
                at: TABLE + 16 * i,
                old: Old::Bytes(entry(m)),
                new: entry(out),
            })
            .collect(),
    }
}

/// What to leave out.
#[derive(Clone, Copy, Debug)]
struct Parts {
    ui: bool,
    prompts: bool,
    loading_art: bool,
    safe_zone: Option<f64>,
}

/// The groups for an output of `out`, their code appended to `a`; `state` as
/// for [`ui::interface`].
fn groups(a: &mut Asm, state: i64, out: (u32, u32), series_s: bool, parts: Parts) -> Vec<Group> {
    let l = Layout {
        out,
        ui: ui_size(out),
    };
    let mut g = Vec::new();
    if !MODES.contains(&out) {
        g.push(mode_table(out));
    }
    // Stock: Series X at 4K, Series S wherever its plane is the stock one.
    let stock_ui = if series_s {
        l.ui == UI_AUTHORED
    } else {
        out == UI_AUTHORED
    };
    if parts.ui && !stock_ui {
        g.push(ui::interface(a, &l, state));
    }
    if !is_sixteen_nine(out) {
        g.push(ui::camera(a, &l));
        if parts.prompts {
            g.push(ui::prompts(a));
        }
        if parts.loading_art {
            g.push(ui::loading_art(a));
        }
        if let Some(min) = parts.safe_zone {
            g.push(ui::safe_zone(a, min));
        }
    }
    a.resolve();
    g
}

/// Our memory: a page of data, then the code.
const DATA_LEN: usize = 0x1000;
const CODE_LEN: usize = 0x2000;

/// Applies what this run's output asks for, one line for all of it on
/// standard output and one a group in the log.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, image_size: usize, series_s: bool) {
    use crate::resolution::Patched;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let Some(out) = crate::resolution::output().filter(|_| enabled()) else {
        return;
    };
    let zone = std::env::var("VICTORY_ULTRAWIDE_SAFE_ZONE").ok();
    let parts = Parts {
        ui: part_enabled("UI"),
        prompts: part_enabled("PROMPTS"),
        loading_art: part_enabled("LOADING_ART"),
        safe_zone: safe_zone_floor(out, zone.as_deref()),
    };
    if groups(&mut Asm::new(0), 0, out, series_s, parts).is_empty() {
        return;
    }
    let Some(page) = crate::output_memory::near(base, image_size, DATA_LEN + CODE_LEN) else {
        tracing::warn!("ultrawide: no memory within reach of the title's image, nothing patched");
        println!("ultrawide      not patched: no memory within reach of the title's image");
        return;
    };
    let code = page + DATA_LEN;
    let mut a = Asm::new(code as i64 - base as i64);
    let groups = groups(&mut a, page as i64 - base as i64, out, series_s, parts);
    assert!(a.c.len() <= CODE_LEN);
    let mut was = 0;
    // SAFETY: fresh writable memory of our own of that length; made
    // read-execute once written (the data page before it stays writable).
    let ready = unsafe {
        std::ptr::copy_nonoverlapping(a.c.as_ptr(), code as *mut u8, a.c.len());
        FlushInstructionCache(GetCurrentProcess(), code as *const _, CODE_LEN);
        VirtualProtect(code as *const _, CODE_LEN, PAGE_EXECUTE_READ, &mut was) != 0
    };
    if !ready {
        tracing::warn!("ultrawide: Windows would not make our code executable, nothing patched");
        println!("ultrawide      not patched: Windows would not make our code executable");
        return;
    }
    let total = groups.len();
    let mut done = Vec::new();
    for g in groups {
        // SAFETY: the caller's promise; read only here.
        let image = unsafe { std::slice::from_raw_parts(base as *const u8, image_size) };
        if let Some(bad) = g.edits.iter().find(|e| !e.stock(image)) {
            tracing::warn!(
                group = g.name,
                site = format_args!("{:#x}", bad.at),
                "ultrawide: not patched, the title's bytes there are not the ones expected (another build?)"
            );
            println!(
                "ultrawide      {}: not patched, title+{:#x} is not stock",
                g.name, bad.at
            );
            continue;
        }
        let failed = g.edits.iter().find_map(|e| {
            // SAFETY: inside the image and stock (checked above), nothing
            // runs it yet.
            match unsafe { crate::resolution::poke(base + e.at, &e.new) } {
                Patched::Failed(why) => Some((e.at, why)),
                _ => None,
            }
        });
        if let Some((at, why)) = failed {
            tracing::warn!(
                group = g.name,
                site = format_args!("{at:#x}"),
                why,
                "ultrawide: only partly patched"
            );
            continue;
        }
        tracing::info!(
            group = g.name,
            places = g.edits.len(),
            w = out.0,
            h = out.1,
            "ultrawide: patched"
        );
        done.push(g.name);
    }
    let ui = ui_size(out);
    println!(
        "ultrawide      {}x{} (interface {}x{}): {} ({}/{total} groups)",
        out.0,
        out.1,
        ui.0,
        ui.1,
        done.join(", "),
        done.len()
    );
}

#[cfg(test)]
mod tests;
