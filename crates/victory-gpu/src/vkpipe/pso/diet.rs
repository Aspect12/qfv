//! What the title's pipelines keep in memory.
//!
//! A heap profile of a city drive (run 2992) had 382 MB held for them, none of
//! it touched while playing: 229 MB of console shader containers and 153 MB of
//! pipelines (some 64,000 of them, 2.4 KB each, of a few thousand programs).
//!
//! **Containers** (`VICTORY_VK_DROP_DXIL`, on; `=0` keeps them all; not to be
//! mistaken for `VICTORY_VK_DXIL_DROP`, the *translations'* DXIL). Once a
//! shader is translated, its container is only read by a SPIR-V translation
//! that the cache lacks, by the rectangle list's stage and by diagnostics. The
//! recorder of `victory warm` keeps every container in a file named by its hash
//! (`pipeline::vk_warm`). So one that nothing asked for in [`COOL_S`] seconds,
//! and whose file holds these very bytes, is let go, and read from the file
//! when it is asked for again (checked by its hash). Without the file
//! (`VICTORY_VK_WARM_RECORD=0`, no cache folder) it stays; so do those that the
//! recorder itself writes in this run, as it borrows them for that
//! ([`Container::deref`]): they go from the next run on.
//!
//! **Pipelines.** Equal states and equal stages are one object for all the
//! pipelines that have them ([`Shared`]).

use std::path::{Path, PathBuf};
use std::sync::Weak;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};

use super::*;

/// `VICTORY_VK_DROP_DXIL`.
pub(crate) fn drop_containers() -> bool {
    crate::toggled!("VICTORY_VK_DROP_DXIL", on)
}

/// Seconds a container stays after it was last asked for.
pub(crate) const COOL_S: u32 = 30;
/// Tries to find a container's file, [`COOL_S`] apart, before it stays for good.
const TRIES: u8 = 4;

/// Containers let go and their bytes; read again; files gone or altered since;
/// bytes that stay as they were lent out ([`Container::deref`]).
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Seconds since the first call.
pub(crate) fn now_s() -> u32 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs() as u32
}

/// Where the warm's recorder keeps the containers.
fn folder() -> Option<PathBuf> {
    #[cfg(windows)]
    return crate::pipeline::cache_dir::dir().map(|d| d.join(crate::pipeline::vk_list::CONTAINERS));
    #[cfg(not(windows))]
    None
}

/// The bytes of a console shader container (module docs).
pub(crate) struct Container {
    /// Their BLAKE3.
    full: [u8; 32],
    len: usize,
    held: Mutex<Option<Arc<[u8]>>>,
    /// Bytes lent out as a plain slice: they stay as long as the shader.
    lent: OnceLock<Arc<[u8]>>,
    /// The folder of the file they were let go for.
    file_in: OnceLock<PathBuf>,
    /// [`now_s`] when last asked for.
    used: AtomicU32,
    tries: AtomicU8,
}

/// What [`Container::cool`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cooled {
    /// Let go.
    Gone,
    /// Asked for not long ago, or gone before.
    Nothing,
    /// There is no file to read them from again.
    Stays,
}

impl Container {
    pub(crate) fn new(bytes: &[u8], full: [u8; 32]) -> Container {
        Container {
            full,
            len: bytes.len(),
            held: Mutex::new(Some(bytes.into())),
            lent: OnceLock::new(),
            file_in: OnceLock::new(),
            used: AtomicU32::new(now_s()),
            tries: AtomicU8::new(0),
        }
    }

    /// Their number (no read).
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// A new pipeline has the shader.
    pub(crate) fn touch(&self) {
        self.used.store(now_s(), Relaxed);
    }

    fn file(&self, folder: &Path) -> PathBuf {
        let hex = blake3::Hash::from_bytes(self.full).to_hex();
        folder.join(format!("{}.cdxil", &hex[..16]))
    }

    /// The bytes, read from their file if they were let go. None at all (said
    /// once a container) if the file has gone since: no shader is empty, so
    /// whoever asked finds that they do not parse.
    pub(crate) fn bytes(&self) -> Arc<[u8]> {
        self.touch();
        let mut held = lock(&self.held);
        if let Some(b) = &*held {
            return b.clone();
        }
        let read = self
            .file_in
            .get()
            .and_then(|folder| std::fs::read(self.file(folder)).ok())
            .filter(|b| *blake3::hash(b).as_bytes() == self.full);
        let Some(read) = read else {
            if COUNTS[3].fetch_add(1, Relaxed) < 16 {
                tracing::error!(
                    container = %&blake3::Hash::from_bytes(self.full).to_hex()[..16],
                    "vk: a shader's container is gone from the cache folder (VICTORY_VK_DROP_DXIL=0 keeps them in memory)"
                );
            }
            return Arc::default();
        };
        COUNTS[2].fetch_add(1, Relaxed);
        let read: Arc<[u8]> = read.into();
        *held = Some(read.clone());
        read
    }

    /// Whether the bytes are in memory.
    pub(crate) fn is_held(&self) -> bool {
        lock(&self.held).is_some()
    }

    /// Whether [`Self::cool`] may let them go at `now` (no look at the disk).
    pub(crate) fn due(&self, now: u32) -> bool {
        now.saturating_sub(self.used.load(Relaxed)) >= COOL_S
            && self.tries.load(Relaxed) < TRIES
            && self.lent.get().is_none()
            && self.is_held()
    }

    /// Lets the bytes go if they are due and `folder` has them.
    pub(crate) fn cool(&self, folder: &Path, now: u32) -> Cooled {
        if !self.due(now) {
            return Cooled::Nothing;
        }
        let Some(bytes) = lock(&self.held).clone() else {
            return Cooled::Nothing;
        };
        let same = std::fs::read(self.file(folder)).is_ok_and(|f| f[..] == bytes[..]);
        if !same || self.file_in.get_or_init(|| folder.to_owned()) != folder {
            self.tries.fetch_add(1, Relaxed);
            self.used.store(now, Relaxed);
            return Cooled::Stays;
        }
        *lock(&self.held) = None;
        COUNTS[0].fetch_add(1, Relaxed);
        COUNTS[1].fetch_add(self.len as u64, Relaxed);
        Cooled::Gone
    }
}

/// The bytes as a slice of the shader's: they stay in memory from then on.
/// ([`Container::bytes`] lets them go again.)
impl std::ops::Deref for Container {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        if let Some(b) = self.lent.get() {
            return b;
        }
        let b = self.bytes();
        if b.is_empty() {
            return &[];
        }
        self.lent.get_or_init(|| {
            COUNTS[4].fetch_add(self.len as u64, Relaxed);
            b
        })
    }
}

/// Starts the thread that lets containers go, once: `each` calls its argument
/// with every shader there is.
pub(crate) fn start(each: fn(&mut dyn FnMut(&Arc<Shader>))) {
    static STARTED: OnceLock<()> = OnceLock::new();
    if STARTED.get().is_some() {
        return;
    }
    STARTED.get_or_init(|| {
        if !drop_containers() {
            return;
        }
        let Some(folder) = folder() else { return };
        let made = std::thread::Builder::new()
            .name("vk-shader-diet".into())
            .spawn(move || {
                victory_vk::background_thread();
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    sweep(each, &folder, now_s());
                }
            });
        if let Err(e) = made {
            tracing::warn!(error = %e, "vk: no thread lets shader containers go");
        }
    });
}

/// Lets go of every container that is due; how many went.
pub(crate) fn sweep(each: fn(&mut dyn FnMut(&Arc<Shader>)), folder: &Path, now: u32) -> usize {
    let mut due = Vec::new();
    each(&mut |s| {
        if s.container.due(now) {
            due.push(s.clone());
        }
    });
    let mut gone = 0;
    for s in &due {
        s.keep_facts();
        gone += usize::from(s.container.cool(folder, now) == Cooled::Gone);
    }
    if gone > 0 {
        let n = |i: usize| COUNTS[i].load(Relaxed);
        tracing::info!(
            gone,
            total = n(0),
            total_mb = n(1) >> 20,
            read_again = n(2),
            lost = n(3),
            lent_mb = n(4) >> 20,
            "vk: shader containers let go (VICTORY_VK_DROP_DXIL=0 keeps them), read from the cache folder when needed"
        );
    }
    gone
}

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
