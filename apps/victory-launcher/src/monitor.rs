//! The size of the monitor Windows shows the taskbar on ("Match monitor").

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How long an answer stands: the window asks at every frame it draws.
const STANDS: Duration = Duration::from_secs(2);

/// The main monitor's size in its own pixels, whatever the desktop's scaling;
/// `None` when Windows does not say.
pub fn size() -> Option<(u32, u32)> {
    type Answer = Option<(Instant, Option<(u32, u32)>)>;
    static LAST: Mutex<Answer> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    match *last {
        Some((at, size)) if at.elapsed() < STANDS => size,
        _ => {
            let size = ask();
            *last = Some((Instant::now(), size));
            size
        }
    }
}

#[cfg(windows)]
fn ask() -> Option<(u32, u32)> {
    /// `DEVMODEW`, of which only the two sizes are read here.
    #[repr(C)]
    struct Mode {
        device: [u16; 32],
        spec_version: u16,
        driver_version: u16,
        size: u16,
        driver_extra: u16,
        fields: u32,
        position_and_orientation: [u32; 4],
        color_to_collate: [u16; 5],
        form: [u16; 32],
        log_pixels: u16,
        bits_per_pixel: u32,
        width: u32,
        height: u32,
        rest: [u32; 10],
    }
    const _: () = assert!(size_of::<Mode>() == 220);
    const CURRENT: u32 = u32::MAX; // ENUM_CURRENT_SETTINGS

    #[link(name = "user32")]
    unsafe extern "system" {
        fn EnumDisplaySettingsW(device: *const u16, mode: u32, out: *mut Mode) -> i32;
    }

    // SAFETY: plain numbers, for which all zeros is a value.
    let mut mode: Mode = unsafe { std::mem::zeroed() };
    mode.size = size_of::<Mode>() as u16;
    // SAFETY: no device name asks for the main monitor; `mode` is a DEVMODEW
    // that says its own size and no driver's extra.
    let said = unsafe { EnumDisplaySettingsW(std::ptr::null(), CURRENT, &mut mode) } != 0;
    (said && mode.width > 0 && mode.height > 0).then_some((mode.width, mode.height))
}

#[cfg(not(windows))]
fn ask() -> Option<(u32, u32)> {
    None
}

#[cfg(test)]
mod tests {
    /// A PC without a monitor says nothing; any other a size that can be one.
    #[test]
    fn the_monitors_size_is_one() {
        if let Some((w, h)) = super::size() {
            assert!(
                (320..=16384).contains(&w) && (240..=16384).contains(&h),
                "{w}x{h}"
            );
        }
        assert_eq!(super::size(), super::size());
    }
}
