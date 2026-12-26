//! When each live backing's page was last named.
//!
//! `VICTORY_MEM_TAKE_DENSE` (on; `=0` off): [`take_newly_named`] finds a named
//! page's backing in the bound table, by its address, not in the map of backed
//! pages.
//!
//! A page's stamp is renewed every [`done_stride`] frames while it is named. In
//! a game that names GiBs weakly that is a sixteenth of the pool with the first
//! release of each frame, and each page was a miss or two in a map of tens of
//! thousands of entries, on the submitting thread with the table's lock held.
//! The bound table and the stamps are arrays that such a take goes through in
//! order.
//!
//! [`take_newly_named`]: super::PageTable::take_newly_named
//! [`done_stride`]: super::done_stride

use super::{Backing, HashMap, RevTable};

/// `VICTORY_MEM_TAKE_DENSE` (module notes).
pub(super) fn take_dense_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TAKE_DENSE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MEM_TAKE_DENSE").map_or(true, |v| v.trim() != "0"))
}

#[cfg(test)]
thread_local! {
    /// The calling thread's own setting of `VICTORY_MEM_TAKE_DENSE`.
    pub(crate) static TAKE_DENSE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[derive(Clone, Copy, Default)]
pub(super) struct Named {
    /// The frame of the take that last named the page.
    pub(super) frame: u32,
    /// That take's number (`Inner::takes`): it counts a page once.
    pub(super) take: u32,
}

/// Backing → [`Named`], laid out as [`RevTable`]. The slot of a backing that no
/// page has holds what the last one left.
#[derive(Default)]
pub(super) struct NamedTable {
    dense: Vec<Vec<Named>>,
    other: HashMap<Backing, Named>,
}

impl NamedTable {
    pub(super) fn slot(&mut self, b: Backing) -> &mut Named {
        let Some((k, p)) = RevTable::dense_at(b) else {
            return self.other.entry(b).or_default();
        };
        if self.dense.len() <= k {
            self.dense.resize_with(k + 1, Vec::new);
        }
        let block = &mut self.dense[k];
        if block.len() <= p {
            block.resize((p + 1).max(64), Named::default());
        }
        &mut block[p]
    }

    /// The frame in which `b`'s page was last named.
    pub(super) fn frame(&self, b: Backing) -> u32 {
        let named = match RevTable::dense_at(b) {
            Some((k, p)) => self.dense.get(k).and_then(|block| block.get(p)),
            None => self.other.get(&b),
        };
        named.map_or(0, |n| n.frame)
    }

    /// `b` is a page's now, last named in `frame`.
    pub(super) fn set(&mut self, b: Backing, frame: u32) {
        *self.slot(b) = Named { frame, take: 0 };
    }

    /// The page of `from` has its backing at `to` now.
    pub(super) fn moved(&mut self, from: Backing, to: Backing) {
        *self.slot(to) = *self.slot(from);
    }
}
