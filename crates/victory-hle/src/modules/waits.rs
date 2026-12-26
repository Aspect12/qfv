//! `VICTORY_TITLE_WAITS` (on; `=0`: not served): what the title's threads
//! sleep on, for the card timeline (`victory_vk`'s `card_gap::title`).
//!
//! **Why** (run 2907): in the slow frames the card stood dry for 4.8 ms while
//! the title's submitting thread slept in no call of ours. Its waits go
//! straight to the system, and nothing said what for.
//!
//! Served only while a card timeline is asked for
//! (`title_timeline::wanted`): in every other run these imports are the
//! system's own, as before. Each function here is the system's call,
//! unchanged. Outside the timeline's window it costs one relaxed load more;
//! inside it a wait is timed, and one of 0.2 ms or more is noted with the kind
//! of its object, the handle, and where in the title it was called from.
//!
//! The title (1.0.2.1) sleeps in `WaitForSingleObject` (its own semaphores,
//! critical sections and job events end there), `WaitForMultipleObjects` and
//! `Sleep`. The rest is here for its DLLs and for other builds. The system's
//! `EnterCriticalSection` and slim locks are not: only the C runtime uses them.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::time::Instant;

use victory_gpu::title_timeline::{self, On, Title};
use windows_sys::Win32::Foundation::{GetLastError, HANDLE, SetLastError};
use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
use windows_sys::Win32::System::Threading as sys;
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export, runtime};

/// Whether to stand in for the system's waits.
pub(crate) fn serving() -> bool {
    title_timeline::wanted()
        && std::env::var("VICTORY_TITLE_WAITS").map_or(true, |v| v.trim() != "0")
}

/// `call`, noted as a wait of `kind` for what `on` says if the window is open
/// and it is long.
#[inline]
fn timed<R>(kind: Title, call: impl FnOnce() -> R, on: impl FnOnce() -> (&'static str, u64)) -> R {
    if !title_timeline::open() {
        return call();
    }
    let from = Instant::now();
    let r = call();
    title_timeline::waited(kind, from, || {
        // SAFETY: the calling thread's last error: a failed wait's is the title's
        // to read, and what is asked here must not change it.
        let error = unsafe { GetLastError() };
        let (what, id) = on();
        let by = runtime::main_image().map_or([0; 3], callers);
        // SAFETY: as above.
        unsafe { SetLastError(error) };
        On { what, id, by }
    });
    r
}

/// The callers in the image at `base`, as offsets, innermost first.
#[cold]
fn callers(base: usize) -> [u32; 3] {
    let mut out = [0; 3];
    let mut frames = [std::ptr::null_mut(); 12];
    // SAFETY: fills at most `frames.len()` return addresses.
    let n = unsafe {
        RtlCaptureStackBackTrace(
            0,
            frames.len() as u32,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let len = image_len(base);
    let inside = frames[..usize::from(n)]
        .iter()
        .map(|&f| (f as usize).wrapping_sub(base))
        .filter(|&at| at < len);
    for (o, at) in out.iter_mut().zip(inside) {
        *o = at as u32;
    }
    out
}

/// The length of the image at `base`, from its headers.
fn image_len(base: usize) -> usize {
    // SAFETY: the title's mapped image: its headers stay readable. `e_lfanew`
    // is at 0x3c, `SizeOfImage` 0x50 behind the signature.
    unsafe {
        let pe = base + (base as *const u8).add(0x3c).cast::<u32>().read_unaligned() as usize;
        ((pe + 0x50) as *const u32).read_unaligned() as usize
    }
}

/// The kind of the object behind `handle`.
#[cold]
fn kind_of(handle: HANDLE) -> &'static str {
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQueryObject(
            handle: HANDLE,
            class: i32,
            out: *mut c_void,
            len: u32,
            needed: *mut u32,
        ) -> i32;
    }
    /// `ObjectTypeInformation`: a `UNICODE_STRING` first, whose text follows
    /// the structure.
    const TYPE: i32 = 2;
    #[repr(C)]
    struct Text {
        bytes: u16,
        room: u16,
        at: *const u16,
    }
    let mut buf = [0u64; 64];
    // SAFETY: `buf` is as long as said, and aligned for the structure.
    let status = unsafe {
        let len = size_of_val(&buf) as u32;
        NtQueryObject(
            handle,
            TYPE,
            buf.as_mut_ptr().cast(),
            len,
            std::ptr::null_mut(),
        )
    };
    if status < 0 {
        // Closed meanwhile, or not ours to ask.
        return "handle";
    }
    // SAFETY: filled in above; the text lies in `buf`.
    let name = unsafe {
        let t = &*buf.as_ptr().cast::<Text>();
        if t.at.is_null() {
            return "handle";
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(t.at, usize::from(t.bytes) / 2))
    };
    match name.as_str() {
        "Event" => "event",
        "Semaphore" => "semaphore",
        "Mutant" => "mutex",
        "Thread" => "thread",
        "Process" => "process",
        "Timer" => "timer",
        "IoCompletion" => "iocp",
        "File" => "file",
        _ => "object",
    }
}

fn one(handle: HANDLE) -> (&'static str, u64) {
    (kind_of(handle), handle as u64)
}

/// The first of several: which one ended the wait does not say what was
/// waited for.
fn first(count: u32, handles: *const HANDLE) -> (&'static str, u64) {
    if count == 0 || handles.is_null() {
        return ("none", 0);
    }
    // SAFETY: the title's array of `count` handles, which the wait has read.
    one(unsafe { handles.read() })
}

// SAFETY (every function): the title's own arguments, to the system's function
// of the same name.

pub extern "system" fn WaitForSingleObject(handle: HANDLE, ms: u32) -> u32 {
    timed(
        Title::WaitObj,
        // SAFETY: see above.
        || unsafe { sys::WaitForSingleObject(handle, ms) },
        || one(handle),
    )
}

pub extern "system" fn WaitForSingleObjectEx(handle: HANDLE, ms: u32, alertable: BOOL) -> u32 {
    timed(
        Title::WaitObj,
        // SAFETY: see above.
        || unsafe { sys::WaitForSingleObjectEx(handle, ms, alertable) },
        || one(handle),
    )
}

pub extern "system" fn WaitForMultipleObjects(
    count: u32,
    handles: *const HANDLE,
    all: BOOL,
    ms: u32,
) -> u32 {
    timed(
        Title::WaitMulti,
        // SAFETY: see above.
        || unsafe { sys::WaitForMultipleObjects(count, handles, all, ms) },
        || first(count, handles),
    )
}

pub extern "system" fn WaitForMultipleObjectsEx(
    count: u32,
    handles: *const HANDLE,
    all: BOOL,
    ms: u32,
    alertable: BOOL,
) -> u32 {
    timed(
        Title::WaitMulti,
        // SAFETY: see above.
        || unsafe { sys::WaitForMultipleObjectsEx(count, handles, all, ms, alertable) },
        || first(count, handles),
    )
}

pub extern "system" fn WaitOnAddress(
    address: *const c_void,
    compare: *const c_void,
    size: usize,
    ms: u32,
) -> BOOL {
    timed(
        Title::WaitAddr,
        // SAFETY: see above.
        || unsafe { sys::WaitOnAddress(address, compare, size, ms) },
        || ("address", address as u64),
    )
}

pub extern "system" fn SleepConditionVariableSRW(
    variable: *mut sys::CONDITION_VARIABLE,
    lock: *mut sys::SRWLOCK,
    ms: u32,
    flags: u32,
) -> BOOL {
    timed(
        Title::WaitAddr,
        // SAFETY: see above.
        || unsafe { sys::SleepConditionVariableSRW(variable, lock, ms, flags) },
        || ("condition", variable as u64),
    )
}

pub extern "system" fn SleepConditionVariableCS(
    variable: *mut sys::CONDITION_VARIABLE,
    section: *mut sys::CRITICAL_SECTION,
    ms: u32,
) -> BOOL {
    timed(
        Title::WaitAddr,
        // SAFETY: see above.
        || unsafe { sys::SleepConditionVariableCS(variable, section, ms) },
        || ("condition", variable as u64),
    )
}

pub extern "system" fn Sleep(ms: u32) {
    timed(
        Title::Sleep,
        // SAFETY: see above.
        || unsafe { sys::Sleep(ms) },
        || ("ms", u64::from(ms)),
    );
}

pub extern "system" fn SleepEx(ms: u32, alertable: BOOL) -> u32 {
    timed(
        Title::Sleep,
        // SAFETY: see above.
        || unsafe { sys::SleepEx(ms, alertable) },
        || ("ms", u64::from(ms)),
    )
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "waits",
        dlls: &["api-ms-win-core-synch-*", "kernel32.dll", "kernelbase.dll"],
        exports: vec![
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(WaitForMultipleObjects),
            hle_export!(WaitForMultipleObjectsEx),
            hle_export!(WaitOnAddress),
            hle_export!(SleepConditionVariableSRW),
            hle_export!(SleepConditionVariableCS),
            hle_export!(Sleep),
            hle_export!(SleepEx),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_INVALID_HANDLE, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
    };

    /// Each is the system's call: what it returns, what it does to the object,
    /// and the last error of one that fails.
    #[test]
    fn the_waits_are_the_systems() {
        // SAFETY: objects of the test's own, closed at the end.
        unsafe {
            let event = sys::CreateEventW(std::ptr::null(), 0, 1, std::ptr::null());
            let sem = sys::CreateSemaphoreW(std::ptr::null(), 0, 4, std::ptr::null());
            assert_eq!(WaitForSingleObject(event, 0), WAIT_OBJECT_0);
            assert_eq!(WaitForSingleObject(event, 1), WAIT_TIMEOUT, "taken");
            sys::ReleaseSemaphore(sem, 1, std::ptr::null_mut());
            let both = [event, sem];
            assert_eq!(
                WaitForMultipleObjects(2, both.as_ptr(), 0, 50),
                WAIT_OBJECT_0 + 1
            );
            assert_eq!(
                WaitForMultipleObjectsEx(2, both.as_ptr(), 1, 1, 0),
                WAIT_TIMEOUT
            );
            assert_eq!(WaitForSingleObjectEx(sem, 1, 0), WAIT_TIMEOUT);
            assert_eq!(WaitForSingleObject(0x7770 as HANDLE, 1), WAIT_FAILED);
            assert_eq!(GetLastError(), ERROR_INVALID_HANDLE);
            let (word, seen) = (5u32, 5u32);
            let at = |w: &u32| std::ptr::from_ref(w).cast();
            assert_eq!(
                WaitOnAddress(at(&word), at(&seen), 4, 1),
                0,
                "the time is up"
            );
            assert_ne!(
                WaitOnAddress(at(&word), at(&6), 4, 1000),
                0,
                "another value"
            );
            let t = Instant::now();
            Sleep(3);
            assert_eq!(SleepEx(3, 0), 0);
            assert!(t.elapsed().as_millis() >= 5);
            assert_eq!((kind_of(event), kind_of(sem)), ("event", "semaphore"));
            assert_eq!(first(2, both.as_ptr()), ("event", event as u64));
            CloseHandle(event);
            CloseHandle(sem);
            assert_eq!(kind_of(sem), "handle", "closed");
        }
    }

    /// The callers are offsets in the image that is asked for (here the test's
    /// own).
    #[test]
    fn the_callers_are_offsets_in_the_image() {
        // SAFETY: the handle of the process's own image.
        let base = unsafe {
            windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(std::ptr::null())
        } as usize;
        let here = callers as *const () as usize - base;
        let by = callers(base);
        assert!((1..image_len(base)).contains(&here));
        assert!(
            by.iter()
                .all(|&at| at != 0 && (at as usize) < image_len(base))
        );
    }

    /// Without a timeline the title keeps the system's own.
    #[test]
    fn they_are_served_for_a_timeline_only() {
        if std::env::var_os("VICTORY_VK_CARD_TIMELINE").is_none() {
            assert!(!serving());
        }
        assert!(module().serves("api-ms-win-core-synch-l1-2-1.dll"));
    }
}
