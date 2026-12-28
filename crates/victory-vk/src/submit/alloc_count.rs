//! Tests: the heap blocks a thread takes, and those it frees that another
//! thread took.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub allocs: u64,
    pub bytes: u64,
    /// Blocks freed that another thread took.
    pub away: u64,
}

impl std::ops::Sub for Counts {
    type Output = Counts;
    fn sub(self, b: Counts) -> Counts {
        Counts {
            allocs: self.allocs - b.allocs,
            bytes: self.bytes - b.bytes,
            away: self.away - b.away,
        }
    }
}

thread_local! {
    static ME: Cell<u32> = const { Cell::new(0) };
    static MINE: Cell<Counts> = const { Cell::new(Counts { allocs: 0, bytes: 0, away: 0 }) };
}
static NEXT: AtomicU32 = AtomicU32::new(1);
/// Every thread's.
static ALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `f`, and what this thread took and freed in it.
pub(crate) fn counted<R>(f: impl FnOnce() -> R) -> (R, Counts) {
    let was = MINE.get();
    let r = f();
    (r, MINE.get() - was)
}

/// Every thread's counts so far.
pub(crate) fn all() -> Counts {
    let [allocs, bytes, away] = std::array::from_fn(|i| ALL[i].load(Relaxed));
    Counts {
        allocs,
        bytes,
        away,
    }
}

fn me() -> u32 {
    if ME.get() == 0 {
        ME.set(NEXT.fetch_add(1, Relaxed));
    }
    ME.get()
}

fn took(bytes: usize) {
    let mut c = MINE.get();
    c.allocs += 1;
    c.bytes += bytes as u64;
    MINE.set(c);
    ALL[0].fetch_add(1, Relaxed);
    ALL[1].fetch_add(bytes as u64, Relaxed);
}

/// Each block has its thread's number ahead of it.
struct Counting;

fn with_head(l: Layout) -> (Layout, usize) {
    let head = l.align().max(16);
    let whole = Layout::from_size_align(l.size() + head, head).expect("a small header");
    (whole, head)
}

// SAFETY: the system's blocks with `head` bytes (a multiple of the alignment)
// ahead of what is handed out; the same layout frees them.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let (whole, head) = with_head(l);
        // SAFETY: a layout of more than zero bytes.
        let at = unsafe { System.alloc(whole) };
        if at.is_null() {
            return at;
        }
        took(l.size());
        // SAFETY: `head` is at least 16 bytes, and `at` aligned to them.
        unsafe {
            at.cast::<u32>().write(me());
            at.add(head)
        }
    }

    unsafe fn dealloc(&self, at: *mut u8, l: Layout) {
        let (whole, head) = with_head(l);
        // SAFETY: as `alloc` made it.
        unsafe {
            let at = at.sub(head);
            if at.cast::<u32>().read() != me() {
                let mut c = MINE.get();
                c.away += 1;
                MINE.set(c);
                ALL[2].fetch_add(1, Relaxed);
            }
            System.dealloc(at, whole);
        }
    }
}

#[global_allocator]
static HEAP: Counting = Counting;
