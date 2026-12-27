//! A copy out of title memory that says when a page of it is not there, and
//! makes no system call. (`victory-gpu`'s `safe_copy` is the same for its title
//! reads; this one is for the crates below it.)
//!
//! The copy is a routine whose code addresses are known. A vectored handler
//! takes an access fault whose instruction pointer lies in it and resumes it at
//! a fixup that returns how many bytes were left. Off Windows nothing is
//! copied.

/// Copies all of `[src, src + dst.len())` into `dst`. `false`: a page of it
/// could not be read, and `dst` holds a part, or nothing is copied on this
/// platform.
pub fn copy_from(src: u64, dst: &mut [u8]) -> bool {
    if dst.is_empty() {
        return true;
    }
    if src == 0 || src.checked_add(dst.len() as u64).is_none() {
        return false;
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        // SAFETY: `dst` is ours to write; a fault on `src` ends the routine
        // through the handler, which is in once `ready` says so.
        sys::ready() && unsafe { sys::victory_mem_safe_copy(dst.as_mut_ptr(), src, dst.len()) == 0 }
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    false
}

/// Whether [`copy_from`] can copy here.
pub fn works() -> bool {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        sys::ready()
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    false
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod sys {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    // `(rcx = dst, rdx = src, r8 = bytes left) -> bytes not copied`. A leaf
    // without a stack, in registers that a callee may change, so that it can be
    // left at the fixup from any instruction; `r8` counts the step that faulted.
    core::arch::global_asm!(
        ".text",
        ".p2align 4",
        ".globl victory_mem_safe_copy",
        "victory_mem_safe_copy:",
        "2:",
        "cmp r8, 64",
        "jb 3f",
        "movdqu xmm0, [rdx]",
        "movdqu xmm1, [rdx + 16]",
        "movdqu xmm2, [rdx + 32]",
        "movdqu xmm3, [rdx + 48]",
        "movdqu [rcx], xmm0",
        "movdqu [rcx + 16], xmm1",
        "movdqu [rcx + 32], xmm2",
        "movdqu [rcx + 48], xmm3",
        "add rdx, 64",
        "add rcx, 64",
        "sub r8, 64",
        "jmp 2b",
        "3:",
        "test r8, r8",
        "jz 4f",
        "mov al, [rdx]",
        "mov [rcx], al",
        "inc rdx",
        "inc rcx",
        "dec r8",
        "jmp 3b",
        ".globl victory_mem_safe_copy_end",
        "victory_mem_safe_copy_end:",
        "4:",
        "xor eax, eax",
        "ret",
        ".globl victory_mem_safe_copy_fixup",
        "victory_mem_safe_copy_fixup:",
        "mov rax, r8",
        "ret",
    );

    unsafe extern "C" {
        pub(super) fn victory_mem_safe_copy(dst: *mut u8, src: u64, len: usize) -> usize;
        static victory_mem_safe_copy_end: u8;
        static victory_mem_safe_copy_fixup: u8;
    }

    /// The start of `EXCEPTION_RECORD`.
    #[repr(C)]
    struct Record {
        code: u32,
    }

    #[repr(C)]
    struct Pointers {
        record: *const Record,
        context: *mut u8,
    }

    type Handler = unsafe extern "system" fn(*mut Pointers) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AddVectoredExceptionHandler(first: u32, handler: Handler) -> *mut c_void;
    }

    const ACCESS_VIOLATION: u32 = 0xC000_0005;
    const GUARD_PAGE: u32 = 0x8000_0001;
    const IN_PAGE_ERROR: u32 = 0xC000_0006;
    const CONTINUE_EXECUTION: i32 = -1;
    const CONTINUE_SEARCH: i32 = 0;
    /// `CONTEXT::Rip` on x86-64.
    const RIP: usize = 0xF8;

    /// The handler is in (put there once, ahead of the crash reporter's).
    pub(super) fn ready() -> bool {
        static IN: OnceLock<bool> = OnceLock::new();
        // SAFETY: the handler touches only the context of a fault in our
        // routine.
        *IN.get_or_init(|| unsafe { !AddVectoredExceptionHandler(1, on_fault).is_null() })
    }

    unsafe extern "system" fn on_fault(p: *mut Pointers) -> i32 {
        // SAFETY: the system passes the exception being dispatched, whose
        // context has its instruction pointer at `RIP`.
        let (code, rip) = unsafe {
            let p = &*p;
            ((*p.record).code, p.context.add(RIP).cast::<usize>())
        };
        let routine = victory_mem_safe_copy as *const () as usize
            ..(&raw const victory_mem_safe_copy_end) as usize;
        // SAFETY: as above.
        if !matches!(code, ACCESS_VIOLATION | GUARD_PAGE | IN_PAGE_ERROR)
            || !routine.contains(&unsafe { rip.read() })
        {
            return CONTINUE_SEARCH;
        }
        // SAFETY: as above.
        unsafe { rip.write((&raw const victory_mem_safe_copy_fixup) as usize) };
        CONTINUE_EXECUTION
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_is_whole_at_every_length_and_offset() {
        let src: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        for len in [0usize, 1, 7, 63, 64, 65, 129, 900] {
            for off in [0usize, 1, 15, 33] {
                let mut dst = vec![0u8; len + 1];
                let ok = copy_from(src.as_ptr() as u64 + off as u64, &mut dst[..len]);
                assert_eq!(ok, works() || len == 0);
                if ok {
                    assert_eq!(dst[..len], src[off..off + len]);
                }
                assert_eq!(dst[len], 0, "nothing past its end");
            }
        }
        assert!(!copy_from(0, &mut [0; 8]));
        assert!(!copy_from(u64::MAX - 3, &mut [0; 8]));
    }

    /// A page that is reserved only, decommitted, without access or gone ends the
    /// copy, from many threads at once, and a copy after it is whole.
    #[cfg(windows)]
    #[test]
    fn a_page_that_is_not_there_ends_the_copy_and_nothing_else() {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(at: *mut u8, len: usize, kind: u32, protect: u32) -> *mut u8;
            fn VirtualFree(at: *mut u8, len: usize, kind: u32) -> i32;
            fn VirtualProtect(at: *mut u8, len: usize, protect: u32, old: *mut u32) -> i32;
        }
        assert!(works());
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    const PAGE: usize = 0x1000;
                    let mut dst = vec![0u8; 8 * PAGE];
                    // SAFETY: a reservation of this thread's own.
                    unsafe {
                        let at = VirtualAlloc(std::ptr::null_mut(), 9 * PAGE, 0x2000, 4);
                        assert!(!at.is_null());
                        assert!(!copy_from(at as u64, &mut dst), "reserved");
                        assert!(!VirtualAlloc(at, 8 * PAGE, 0x1000, 4).is_null());
                        at.write_bytes(5, 8 * PAGE);
                        for _ in 0..50 {
                            assert!(copy_from(at as u64, &mut dst));
                            assert!(dst.iter().all(|b| *b == 5));
                            assert!(!copy_from(at as u64 + 1, &mut dst), "past its end");
                            for page in [0, 3, 7] {
                                let gone = at.add(page * PAGE);
                                assert_ne!(VirtualFree(gone, PAGE, 0x4000), 0);
                                assert!(!copy_from(at as u64, &mut dst), "page {page}");
                                assert!(!VirtualAlloc(gone, PAGE, 0x1000, 4).is_null());
                                gone.write_bytes(5, PAGE);
                                let mut old = 0;
                                assert_ne!(VirtualProtect(gone, PAGE, 1, &mut old), 0);
                                assert!(!copy_from(at as u64, &mut dst), "no access");
                                assert_ne!(VirtualProtect(gone, PAGE, 4, &mut old), 0);
                            }
                        }
                        assert_ne!(VirtualFree(at, 0, 0x8000), 0);
                        assert!(!copy_from(at as u64, &mut dst), "released");
                    }
                });
            }
        });
    }
}
