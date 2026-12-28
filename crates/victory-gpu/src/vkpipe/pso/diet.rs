//! What the title's pipelines keep in memory.
//!
//! A heap profile of a city drive (run 2992) had 153 MB of pipelines (some
//! 64,000 of them, 2.4 KB each, of a few thousand programs), hardly touched
//! while playing. Equal states and equal stages are one object for all the
//! pipelines that have them ([`Shared`]).

use std::sync::Weak;

use super::*;

/// Equal values as one object, as long as someone has it.
pub(crate) struct Shared<T> {
    by_key: HashMap<[u8; 32], Weak<T>>,
    /// Entries at which the dead ones are looked for.
    look_at: usize,
}

impl<T: PartialEq> Shared<T> {
    pub(crate) fn new() -> Self {
        Shared {
            by_key: HashMap::new(),
            look_at: 1024,
        }
    }

    /// `value`, or the one equal to it that `key` (made of all of it) names.
    pub(crate) fn of(&mut self, key: [u8; 32], value: T) -> Arc<T> {
        if let Some(had) = self.by_key.get(&key).and_then(Weak::upgrade)
            && *had == value
        {
            return had;
        }
        if self.by_key.len() >= self.look_at {
            self.by_key.retain(|_, w| w.strong_count() > 0);
            self.look_at = (self.by_key.len() * 2).max(1024);
        }
        let new = Arc::new(value);
        self.by_key.insert(key, Arc::downgrade(&new));
        new
    }
}

/// The one object of states equal to `state`.
pub(in crate::vkpipe) fn share_state(state: PsoState) -> Arc<PsoState> {
    static STATES: OnceLock<Mutex<Shared<PsoState>>> = OnceLock::new();
    let mut h = blake3::Hasher::new();
    for w in state.encode() {
        h.update(&w.to_le_bytes());
    }
    lock(STATES.get_or_init(|| Mutex::new(Shared::new()))).of(*h.finalize().as_bytes(), state)
}

/// The one object of stages equal to `stage`.
pub(in crate::vkpipe) fn share_stage(stage: Prepared) -> Arc<Prepared> {
    static STAGES: OnceLock<Mutex<Shared<Prepared>>> = OnceLock::new();
    let mut h = blake3::Hasher::new();
    h.update(&stage.hash);
    h.update(&[stage.stage as u8]);
    h.update(&stage.root.key_bytes());
    lock(STAGES.get_or_init(|| Mutex::new(Shared::new()))).of(*h.finalize().as_bytes(), stage)
}
