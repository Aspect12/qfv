//! Whether a class A texture's bytes are all committed before the CPU
//! reads them (main 12-12, runs 2182/2183: a detile read past a small class
//! A block at 0x100000000 into reserved or unmapped memory).
//!
//! W43 (`VICTORY_VK_CLASS_A_FAST_COMMIT`, on; `=0` off): the question was one
//! `VirtualQuery` per region the texture spans, on every class A upload.
//! Windows answers it by walking the page tables from the address to the
//! end of the run of pages in the same state, which inside the title's
//! multi-GB committed pools took 20-27 ms a call (run 2348, F0 `prep_split`:
//! `A[d]` 5.5 s over 276 uploads of one 2560x1440 texture, while hashing all
//! its bytes took 0.46 s). Now, in order:
//! 1. **read whole**: this same call has just read every byte of the
//!    texture (its pre-hash or fused hash of whole subresources), so they
//!    are committed ([`read_covers`]);
//! 2. **table**: one span of [`victory_mem::committed`] (the commits the
//!    runtime saw, less every decommit, release or protection it saw) holds
//!    them all;
//! 3. **OS**: else Windows is asked, as before (memory committed some way
//!    the table never saw, or run 2182's texture past its block).
//!
//! What gets to 3 is the title's own `HeapAlloc` memory, every time: its heap
//! gives pages back without a call that the runtime sees, so no answer may be
//! kept (`qc[hits=0 admitted=0 refused_untracked=2885]` in 10 s of run 2944,
//! 0.16 ms each, nearly all of it `VirtualQuery`'s walk past the texture to the
//! end of the heap's region). The question is now put for the texture's own
//! pages ([`resident`], `VICTORY_VK_COMMIT_RESIDENT`, on; `=0` off): a page in
//! the working set is committed. Nothing is remembered; a texture with a page
//! that is not there (paged out, never touched, no access) is asked of
//! `VirtualQuery` as before.
//!
//! A texture of up to 256 KiB is not asked about at all
//! (`VICTORY_VK_TEX_SAFE_COPY`, on; `=0` off): run 2971 took 38 to 59 us a
//! question, behind other threads' changes to the address space. Its bytes are
//! copied into a buffer of ours, by a copy that ends at a page that is not there
//! ([`victory_mem::safe_copy`]), and detiled from it ([`class_a_source`]). A copy
//! cut short is asked about as before.
//!
//! Off, every check asks Windows.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_mem::Range;

/// How a check was answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// Nothing to check.
    Empty,
    /// The call read every byte already.
    ReadWhole,
    /// [`victory_mem::committed`] holds it.
    Table,
    /// `VirtualQuery` (or the platform's answer).
    Os,
}

/// Pages of the largest texture that [`resident`] is asked about. It takes some
/// 50 ns a page (under wine), a walk 90 to 160 us in the game, and the textures
/// asked about there are of 12 KB as a rule.
#[cfg(windows)]
const RESIDENT_MOST: u64 = 512;

/// `[textures all resident, ns, others, ns of their VirtualQuery]` since the
/// last [`take_ways`].
static ASKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn resident_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_VK_COMMIT_RESIDENT")
            .map_or(true, |v| !matches!(v.trim(), "0" | "off"))
    })
}

/// Whether every page of `[address, address + len)` is in the process's working
/// set now, so committed; and whether all are private and readable. `None`: one
/// is not, or it was not asked (`QueryWorkingSetEx` looks up each page by itself
/// and stops at none).
#[cfg(windows)]
fn resident(address: u64, len: u64) -> Option<bool> {
    use std::ffi::c_void;
    /// `PSAPI_WORKING_SET_EX_INFORMATION`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Page {
        at: u64,
        /// Bit 0: valid. Bits 4 to 14: its protection. Bit 15: shareable.
        is: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn K32QueryWorkingSetEx(process: *mut c_void, pages: *mut c_void, bytes: u32) -> i32;
    }
    const AT_ONCE: usize = 256;
    let (start, end) = victory_mem::committed::pages_of(address, len)?;
    if (end - start) / victory_mem::committed::OS_PAGE > RESIDENT_MOST {
        return None;
    }
    let mut plain = true;
    let mut pages = [Page { at: 0, is: 0 }; AT_ONCE];
    let mut at = start;
    while at < end {
        let mut n = 0;
        while n < AT_ONCE && at < end {
            pages[n] = Page { at, is: 0 };
            at += victory_mem::committed::OS_PAGE;
            n += 1;
        }
        // SAFETY: `-1` is the process's own pseudo handle; the call writes the
        // `n` entries, whose addresses it looks up and never follows.
        let ok = unsafe {
            K32QueryWorkingSetEx(
                -1isize as *mut c_void,
                pages.as_mut_ptr().cast(),
                (n * size_of::<Page>()) as u32,
            )
        };
        if ok == 0 || pages[..n].iter().any(|p| p.is & 1 == 0) {
            return None;
        }
        plain &= pages[..n].iter().all(|p| {
            let protect = (p.is >> 4 & 0x7ff) as u32;
            p.is >> 15 & 1 == 0 && victory_mem::committed::readable_protect(protect)
        });
    }
    Some(plain)
}

#[cfg(not(windows))]
fn resident(_address: u64, _len: u64) -> Option<bool> {
    None
}

/// The largest texture that is copied rather than asked about.
const COPY_MOST: u64 = 256 << 10;

/// `[textures copied, ns, copies that met a missing page]` since the last
/// [`take_ways`].
static COPIED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        victory_mem::safe_copy::works()
            && std::env::var("VICTORY_VK_TEX_SAFE_COPY")
                .map_or(true, |v| !matches!(v.trim(), "0" | "off"))
    })
}

/// Where a class A texture's bytes are read from.
pub(crate) enum Source {
    /// They are not all committed: from nowhere.
    None,
    /// The title's memory: all committed.
    Title,
    /// All of them, copied.
    Copy(Copied),
}

thread_local! {
    static SPARE: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}

/// A texture's bytes, in a buffer that the thread keeps.
pub(crate) struct Copied {
    buf: Vec<u8>,
    len: usize,
}

impl Copied {
    /// `None`: too large, or not all there.
    fn of(address: u64, len: u64) -> Option<Copied> {
        if len > COPY_MOST {
            return None;
        }
        let t = std::time::Instant::now();
        let mut c = Copied {
            buf: SPARE.take(),
            len: len as usize,
        };
        if c.buf.len() < c.len {
            c.buf.resize(c.len, 0);
        }
        let whole = victory_mem::safe_copy::copy_from(address, &mut c.buf[..len as usize]);
        COPIED[if whole { 0 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        COPIED[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        whole.then_some(c)
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl Drop for Copied {
    fn drop(&mut self) {
        SPARE.set(std::mem::take(&mut self.buf));
    }
}

/// Where to read a class A texture's `[address, address + len)` from, `read`
/// being the ranges this call read in full so far ([`class_a_committed`]).
/// `copy`: whether a copy will do (not for memory that is slow to read, which
/// the caller copies in its own way).
pub(crate) fn class_a_source(address: u64, len: u64, read: &[Range], copy: bool) -> Source {
    source(copy && copy_on(), address, len, read)
}

fn source(copy: bool, address: u64, len: u64, read: &[Range]) -> Source {
    // What is known is read in place, for nothing.
    let known = || {
        victory_mem::committed::enabled()
            && (read_covers(address, len, read)
                || victory_mem::committed::known_committed(address, len)
                || victory_mem::committed::verified_committed(address, len))
    };
    if copy
        && len != 0
        && !known()
        && let Some(c) = Copied::of(address, len)
    {
        return Source::Copy(c);
    }
    match class_a_committed(address, len, read) {
        true => Source::Title,
        false => Source::None,
    }
}

/// Checks answered `[read whole, table, OS]` since the last [`take_ways`].
static WAYS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `[read whole, table, OS]` answers since the last call. Says how those of the
/// OS were had.
pub(crate) fn take_ways() -> [u64; 3] {
    let [n, ns, others, others_ns] = ASKED.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    if n + others != 0 {
        tracing::info!(
            "vk commit checks of untracked memory: resident={n} ({:.2} ms) queried={others} ({:.2} ms)",
            ns as f64 / 1e6,
            others_ns as f64 / 1e6
        );
    }
    let [n, ns, cut] = COPIED.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    if n + cut != 0 {
        tracing::info!(
            "vk class A textures copied unasked: n={n} cut_short={cut} ({:.2} ms)",
            ns as f64 / 1e6
        );
    }
    std::array::from_fn(|i| WAYS[i].swap(0, Ordering::Relaxed))
}

/// Whether `[address, address + len)` is committed memory all through, by
/// asking the OS (one `VirtualQuery` per region it spans; Linux has no such
/// question: true). Not cached here (H32: [`os_committed_cached`], which the
/// check uses, caches what it may; this one is the tests').
#[cfg(test)]
pub(crate) fn os_committed(address: u64, len: u64) -> bool {
    os_query(address, len).0
}

/// The OS's answer for `[address, address + len)`: committed all through,
/// and (H32) all of it private and readable (the verified cache's admission
/// asks it), plus the first region's allocation base and size (diagnostics).
fn os_query(address: u64, len: u64) -> (bool, bool, u64, u64) {
    if len == 0 {
        return (true, false, 0, 0);
    }
    let end = address.saturating_add(len);
    let mut at = address;
    let (mut private, mut first) = (true, None);
    while at < end {
        let Some(r) = victory_mem::platform::region_of(at) else {
            // No answer (Linux): the module's contract stands.
            return (cfg!(not(windows)), false, 0, 0);
        };
        if !r.committed || r.size == 0 {
            return (false, false, r.alloc_base, r.size);
        }
        private &= r.private && r.readable;
        first.get_or_insert((r.alloc_base, r.size));
        at = r.base.saturating_add(r.size);
    }
    let (base, region_size) = first.unwrap_or((0, 0));
    (true, private, base, region_size)
}

/// H32 (`VICTORY_VK_COMMIT_CACHE`, on; `=0` off): [`os_committed`], and a
/// yes is cached in [`victory_mem::committed`]'s verified cache when its
/// generation rule allows (no decommit, release, unmap or unreadable
/// protection the runtime sees started or ended while the OS was asked, and
/// the bytes are private memory inside one of the title's own
/// reservations). A yes inside memory the runtime cannot see go is never
/// cached; the first such allocations are named once (`untracked`).
pub(crate) fn os_committed_cached(address: u64, len: u64) -> bool {
    let mut base = 0;
    let mut region_size = 0;
    let mut priv_read = false;
    let (ok, why) = victory_mem::committed::verify_with(address, len, |a, l| {
        let t = std::time::Instant::now();
        let there = if resident_on() { resident(a, l) } else { None };
        let (ok, private, b, rsz) = match there {
            // (Its region is not looked up: the page stands for it.)
            Some(plain) => (true, plain, a & !0xffff, 0),
            None => os_query(a, l),
        };
        let i = if there.is_some() { 0 } else { 2 };
        ASKED[i].fetch_add(1, Ordering::Relaxed);
        ASKED[i + 1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        base = b;
        region_size = rsz;
        priv_read = private;
        (ok, private)
    });
    if why == Some(victory_mem::committed::Refused::Untracked) {
        note_untracked(address, len, base, region_size, priv_read);
    }
    ok
}

/// The first few allocations the cache refused as untracked, named once
/// each (H32: where class A sources live that no tracked region holds).
fn note_untracked(address: u64, len: u64, alloc_base: u64, region_size: u64, priv_read: bool) {
    static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    const MOST: usize = 16;
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() >= MOST || seen.contains(&alloc_base) {
        return;
    }
    seen.push(alloc_base);
    tracing::info!(
        address = format_args!("{address:#x}"),
        len,
        alloc_base = format_args!("{alloc_base:#x}"),
        region_size,
        priv_read,
        n = seen.len(),
        "vk h32 commit cache: a class A source the OS says is committed, outside the title's tracked reservations (or not private and readable): not cached"
    );
}

/// Whether the ranges `read` (title bytes this call read in full) together
/// hold every byte of `[base, base + size)` (empty: true).
pub(crate) fn read_covers(base: u64, size: u64, read: &[Range]) -> bool {
    if size == 0 {
        return true;
    }
    let Some(end) = base.checked_add(size) else {
        return false;
    };
    let mut rs: Vec<(u64, u64)> = read
        .iter()
        .filter(|r| r.end > r.start)
        .map(|r| (r.start, r.end))
        .collect();
    rs.sort_unstable();
    let mut at = base;
    for (s, e) in rs {
        if s > at {
            break;
        }
        at = at.max(e);
        if at >= end {
            return true;
        }
    }
    at >= end
}

/// The check's order (module docs), with its sources given: `fast` the
/// switch, `read_whole` whether this call read every byte, `table` and `os`
/// the two questions. The OS is asked only when nothing before answered
/// yes; off, only the OS is asked.
pub(crate) fn decide(
    fast: bool,
    read_whole: impl FnOnce() -> bool,
    address: u64,
    len: u64,
    table: impl FnOnce(u64, u64) -> bool,
    os: impl FnOnce(u64, u64) -> bool,
) -> (bool, Way) {
    if len == 0 {
        return (true, Way::Empty);
    }
    if fast {
        if read_whole() {
            return (true, Way::ReadWhole);
        }
        if table(address, len) {
            return (true, Way::Table);
        }
    }
    (os(address, len), Way::Os)
}

/// Whether a class A texture's `[address, address + len)` is all committed,
/// `read` being the ranges this call read in full so far ([`decide`];
/// counted in [`take_ways`]). H32: the table's question is also put to the
/// verified cache (its hits count as table answers in `qk`, and apart in
/// `qc`), and the OS's yes is cached when it may be
/// ([`os_committed_cached`]).
pub(crate) fn class_a_committed(address: u64, len: u64, read: &[Range]) -> bool {
    let (ok, way) = decide(
        victory_mem::committed::enabled(),
        || read_covers(address, len, read),
        address,
        len,
        |a, l| {
            victory_mem::committed::known_committed(a, l)
                || victory_mem::committed::verified_committed(a, l)
        },
        os_committed_cached,
    );
    let slot = match way {
        Way::Empty => None,
        Way::ReadWhole => Some(0),
        Way::Table => Some(1),
        Way::Os => Some(2),
    };
    if let Some(i) = slot {
        WAYS[i].fetch_add(1, Ordering::Relaxed);
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn r(start: u64, end: u64) -> Range {
        Range { start, end }
    }

    #[test]
    fn read_covers_only_every_byte_of_the_texture() {
        let base = 0x10_0000u64;
        let size = 0x3_0000u64;
        // One subresource read whole: the whole texture (m1).
        assert!(read_covers(base, size, &[r(base, base + size)]));
        // Longer than the texture is fine.
        assert!(read_covers(
            base,
            size,
            &[r(base - 0x10, base + size + 0x10)]
        ));
        // Several, out of order, touching or overlapping.
        assert!(read_covers(
            base,
            size,
            &[
                r(base + 0x2_0000, base + size),
                r(base, base + 0x1_0000),
                r(base + 0x8000, base + 0x2_0000),
            ]
        ));
        // Mip 0 of a texture with more mips: not every byte.
        assert!(!read_covers(base, size, &[r(base, base + 0x2_0000)]));
        // A gap in the middle (a mip not read).
        assert!(!read_covers(
            base,
            size,
            &[r(base, base + 0x1_0000), r(base + 0x1_1000, base + size)]
        ));
        // Starting after the base.
        assert!(!read_covers(base, size, &[r(base + 1, base + size)]));
        // Nothing read; empty ranges count for nothing.
        assert!(!read_covers(base, size, &[]));
        assert!(!read_covers(base, size, &[r(base, base)]));
        // An empty texture needs nothing; one past the address space fails.
        assert!(read_covers(base, 0, &[]));
        assert!(!read_covers(u64::MAX - 4, 16, &[r(0, u64::MAX)]));
    }

    #[test]
    fn decide_asks_the_os_only_when_nothing_before_says_yes() {
        fn os_says(asked: &Cell<u32>, ok: bool) -> impl FnOnce(u64, u64) -> bool + '_ {
            move |_, _| {
                asked.set(asked.get() + 1);
                ok
            }
        }
        let asked = Cell::new(0u32);
        let os = |ok: bool| os_says(&asked, ok);
        // Read whole: neither the table nor the OS is asked.
        let tabled = Cell::new(false);
        let d = decide(
            true,
            || true,
            0x1000,
            0x1000,
            |_, _| {
                tabled.set(true);
                true
            },
            os(false),
        );
        assert_eq!(d, (true, Way::ReadWhole));
        assert!(!tabled.get());
        assert_eq!(asked.get(), 0);
        // In the table.
        let d = decide(true, || false, 0x1000, 0x1000, |_, _| true, os(false));
        assert_eq!(d, (true, Way::Table));
        assert_eq!(asked.get(), 0);
        // Not known: the OS says, yes or no (run 2182's texture: no).
        let d = decide(true, || false, 0x1000, 0x1000, |_, _| false, os(true));
        assert_eq!(d, (true, Way::Os));
        let d = decide(true, || false, 0x1000, 0x1000, |_, _| false, os(false));
        assert_eq!(d, (false, Way::Os));
        assert_eq!(asked.get(), 2);
        // Off (`VICTORY_VK_CLASS_A_FAST_COMMIT=0`): only the OS, even when
        // the call read everything and the table holds it.
        let d = decide(false, || true, 0x1000, 0x1000, |_, _| true, os(false));
        assert_eq!(d, (false, Way::Os));
        assert_eq!(asked.get(), 3);
        // Nothing to check.
        let d = decide(true, || false, 0x1000, 0, |_, _| false, os(false));
        assert_eq!(d, (true, Way::Empty));
        assert_eq!(asked.get(), 3);
    }

    /// The table path end to end with the real table and OS question: a
    /// span noted (the address is mapped by no one), a texture inside it is
    /// answered by the table; one running past it (run 2182) goes to the
    /// OS, which on Windows says no; once the span is gone, the OS answers.
    #[test]
    fn a_noted_span_answers_and_a_texture_past_it_goes_to_the_os() {
        if !victory_mem::committed::enabled() {
            return;
        }
        let at = 0x7d00_0000_0000u64;
        let ask = |a: u64, l: u64| {
            decide(
                true,
                || false,
                a,
                l,
                victory_mem::committed::known_committed,
                os_committed,
            )
        };
        victory_mem::committed::note_committed(at, 0x2_0000, 0x04);
        assert_eq!(ask(at + 0x100, 0x1_0000), (true, Way::Table));
        assert_eq!(ask(at, 0x40_0000), (cfg!(not(windows)), Way::Os));
        drop(victory_mem::committed::going(at + 0x1_0000, 0x10));
        assert_eq!(ask(at + 0x100, 0x1_0000), (cfg!(not(windows)), Way::Os));
        assert_eq!(ask(at, 0x1_0000), (true, Way::Table));
        drop(victory_mem::committed::going(at, 0x2_0000));
        assert_eq!(ask(at, 0x1_0000), (cfg!(not(windows)), Way::Os));
    }

    /// H32: the OS's yes for memory no tracked title region holds (this
    /// test's own heap buffer) is never cached; the answer is the OS's.
    #[test]
    fn heap_memory_is_answered_but_never_cached() {
        let v = vec![1u8; 0x2_0000];
        let at = v.as_ptr() as u64;
        assert!(os_committed_cached(at, v.len() as u64));
        assert!(!victory_mem::committed::verified_committed(
            at,
            v.len() as u64
        ));
    }

    /// The working set's answer is `VirtualQuery`'s, page by page, whatever
    /// becomes of the memory; and one that is not there is not said to be.
    #[cfg(windows)]
    #[test]
    fn the_working_set_never_calls_a_page_committed_that_is_not() {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn VirtualAlloc(at: *mut u8, len: usize, kind: u32, protect: u32) -> *mut u8;
            fn VirtualFree(at: *mut u8, len: usize, kind: u32) -> i32;
        }
        const COMMIT: u32 = 0x1000;
        const RESERVE: u32 = 0x2000;
        const DECOMMIT: u32 = 0x4000;
        const RELEASE: u32 = 0x8000;
        const PAGES: u64 = 400;
        let len = PAGES * 0x1000;
        // SAFETY: a reservation of our own, used only while it is there.
        unsafe {
            let at = VirtualAlloc(std::ptr::null_mut(), len as usize, RESERVE, 4);
            assert!(!at.is_null());
            let base = at as u64;
            assert_eq!(resident(base, len), None, "reserved");
            assert!(!os_committed_cached(base, len));
            assert!(!VirtualAlloc(at, len as usize, COMMIT, 4).is_null());
            at.write_bytes(1, len as usize);
            assert_eq!(resident(base, len), Some(true));
            assert_eq!(resident(base + 5, len - 9), Some(true));
            // Its yes is not kept: the page's going is no call of the runtime's.
            assert!(os_committed_cached(base, len));
            for page in [0, 260, PAGES - 1] {
                let gone = (base + page * 0x1000) as *mut u8;
                assert_ne!(VirtualFree(gone, 0x1000, DECOMMIT), 0);
                assert_eq!(resident(base, len), None, "page {page}");
                assert!(!os_committed_cached(base, len), "page {page}");
                assert!(!VirtualAlloc(gone, 0x1000, COMMIT, 4).is_null());
                assert!(os_committed_cached(base, len), "never touched");
                gone.write_bytes(1, 0x1000);
            }
            assert_eq!(resident(base, len), Some(true));
            assert_eq!(resident(base, len + 0x1000), None, "past its end");
            assert_eq!(resident(base, (RESIDENT_MOST + 1) << 12), None);
            assert_ne!(VirtualFree(at, 0, RELEASE), 0);
            assert_eq!(resident(base, len), None, "released");
        }
    }

    /// A texture in heap memory is copied; one that is known, too large or not
    /// all there is not, and the last is not read at all.
    #[test]
    fn a_small_texture_is_copied_unless_a_page_is_missing() {
        let v: Vec<u8> = (0..0x5_0000u32).map(|i| (i / 3) as u8).collect();
        let at = v.as_ptr() as u64;
        let from = |copy, a, len, read: &[Range]| source(copy, a, len, read);
        for len in [1u64, 100, 0x3000, COPY_MOST] {
            match from(true, at + 7, len, &[]) {
                Source::Copy(c) => assert_eq!(c.bytes(), &v[7..7 + len as usize]),
                Source::Title => assert!(!victory_mem::safe_copy::works()),
                Source::None => panic!("{len} bytes that are there"),
            }
        }
        assert!(matches!(from(true, at, COPY_MOST + 1, &[]), Source::Title));
        assert!(matches!(from(false, at, 100, &[]), Source::Title));
        let known = victory_mem::committed::enabled();
        let whole = from(true, at, 100, &[r(at, at + 100)]);
        assert!(!known || matches!(whole, Source::Title));
        // Mapped by no one (run 2182): off Windows nothing says so.
        let none = from(true, 0x7e00_0000_0000, 0x3000, &[]);
        assert_eq!(matches!(none, Source::None), cfg!(windows));
    }

    /// A copy against a question, by the texture's size. Prints. (wine's
    /// question is far cheaper than the game's.)
    #[cfg(windows)]
    #[test]
    fn serial_bench_copy_against_question() {
        let v = vec![1u8; 64 << 20];
        let at = (v.as_ptr() as u64).next_multiple_of(0x1000);
        for kb in [4u64, 12, 64, 256] {
            let time = |f: &dyn Fn(u64)| {
                let t = std::time::Instant::now();
                for i in 0..2000 {
                    f(at + (i % 200) * 0x4_0000);
                }
                t.elapsed().as_nanos() as f64 / 2e6
            };
            eprintln!(
                "{kb} KiB: copy {:.2} us, resident {:.2} us, query {:.2} us",
                time(&|a| assert!(Copied::of(a, kb << 10).is_some())),
                time(&|a| assert!(resident(a, kb << 10).is_some())),
                time(&|a| assert!(os_query(a, kb << 10).0)),
            );
        }
    }

    /// What a check takes in a large heap region, by the texture's size. Prints.
    /// (wine's numbers: it reads `/proc/self/pagemap`.)
    #[cfg(windows)]
    #[test]
    fn serial_bench_commit_checks() {
        let v = vec![1u8; 256 << 20];
        let at = (v.as_ptr() as u64).next_multiple_of(0x1000);
        for kb in [16u64, 64, 256, 1024, 2048] {
            let time = |f: &dyn Fn(u64)| {
                let t = std::time::Instant::now();
                for i in 0..200 {
                    f(at + i * 0x1_0000);
                }
                t.elapsed().as_nanos() as f64 / 200e3
            };
            eprintln!(
                "{kb} KiB: query {:.1} us, resident {:.1} us",
                time(&|a| assert!(os_query(a, kb << 10).0)),
                time(&|a| assert!(resident(a, kb << 10).is_some())),
            );
        }
    }

    /// A buffer of our own, unknown to the table, is answered by the OS.
    #[test]
    fn heap_memory_unknown_to_the_table_is_asked_of_the_os() {
        let v = vec![1u8; 0x2_0000];
        let at = v.as_ptr() as u64;
        assert!(os_committed(at, v.len() as u64));
        assert!(class_a_committed(at, v.len() as u64, &[]));
        // Read whole by the call: answered without either question.
        assert!(class_a_committed(
            at,
            v.len() as u64,
            &[Range {
                start: at,
                end: at + v.len() as u64
            }]
        ));
    }
}
