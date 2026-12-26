//! Where the driver keeps what it compiles for us: NVIDIA's has a cache of
//! its own on disk, and that one is put in our folder and relied on.
//!
//! **A `VkPipelineCache` blob does not carry over there.** NVIDIA's driver
//! (seen on 621.40) trains a zstd dictionary once its own cache holds
//! about 50 MB of pipelines, and packs everything it makes from then on
//! with it, in every `VkPipelineCache` of the process too. The blob has the
//! dictionary in it (an entry named `_NVDICT_`), but a process that is given
//! the blob does not read those entries: they are compiled again. So a blob
//! of a few hundred MB was loaded (into RAM, whole), grown, written every
//! few minutes and never hit: what made a warmed game start quickly was the
//! driver's own cache beside it. That one works, dictionary and all, but by
//! default it is one file per path of the exe, cut back at a size the user
//! never sees, so another folder or another game's shaders undid a warm-up
//! of an hour.
//!
//! **So on NVIDIA** ([`settle`], before the driver is loaded): its cache goes
//! to [`FOLDER`] beside our own files, under one name whatever the exe is
//! called, with room for 3 GiB of it ([`SIZE_CAP`]); and once it is seen to work there
//! ([`DriverCache::keeps`]: a driver or a user can have it switched off)
//! pipelines are made with no `VkPipelineCache` and no blob is saved. The
//! driver writes each pipeline as it is made, so there is nothing to
//! save and nothing to lose. Every other driver keeps the blob.
//!
//! **Its file must stay under 4 GiB.** Past 2^32 bytes the driver goes on
//! appending to the `.bin` but finds nothing it wrote there again: on an RTX
//! 5070 Ti a warmed run compiled 113 slow pipelines with a cache of 4.48 GB
//! and none with one of 0.64 GB. So the driver is left to cut its cache back,
//! and one that is already too large is removed at startup
//! ([`remove_overgrown`]).

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::SystemTime;

/// The driver's folder, in the `vk` folder of a pipeline folder.
pub const FOLDER: &str = "driver";

/// What NVIDIA's driver reads (documented in the README of its Linux
/// driver; the Windows one reads them too): the folder, the name of the
/// file in it (else made from the exe's path), the size it is cut back to.
/// (`__GL_SHADER_DISK_CACHE_SKIP_CLEANUP` would have it never cut back: it is
/// not set, see the module docs.)
const PATH: &str = "__GL_SHADER_DISK_CACHE_PATH";
const NAME: &str = "__GL_SHADER_DISK_CACHE_APP_NAME";
const SIZE: &str = "__GL_SHADER_DISK_CACHE_SIZE";

/// The name of the driver's file ([`NAME`]).
const OURS: &str = "victory";

/// The size the driver cuts its cache back to: 3 GiB, well under the 2^32
/// bytes past which it finds nothing new.
const SIZE_CAP: u64 = 3 << 30;

/// A `.bin` this long is past 2^32 bytes, or about to be: it is removed.
const OVERGROWN: u64 = 3_800_000_000;

/// `0`: an overgrown cache is left as it is. [`settle`] sets it once it has
/// looked, so the children of a warm-up, which share its cache, never take
/// it from under each other.
const RESET: &str = "VICTORY_VK_DRIVER_CACHE_RESET";

/// What a warm-up notes in the `vk` folder about the pipelines it left in the
/// driver's cache (`victory_gpu::pipeline::warm_stamp`, and the progress of
/// `victory warm`): untrue once that cache is removed.
const WARM_NOTES: [&str; 2] = ["warm-stamp.txt", "warm-progress.txt"];

/// Has NVIDIA's driver keep its cache in `vk/driver`. Called when the folder
/// of the pipelines is settled, before anything loads the driver (which
/// reads its settings then); another driver reads none of this. What the
/// user has set stays.
pub fn settle(vk: &Path) {
    for (name, value) in prepare(vk, &|name| std::env::var_os(name), OVERGROWN) {
        // SAFETY: at startup, before the Vulkan loader is loaded; nothing
        // else in the process writes these, and only the driver and this
        // module read them.
        unsafe { std::env::set_var(name, value) };
    }
}

/// Makes the driver's folder and removes a cache of `overgrown` bytes or more
/// from it. Returns the variables to set: those `get` has no value for.
fn prepare(
    vk: &Path,
    get: &dyn Fn(&str) -> Option<OsString>,
    overgrown: u64,
) -> Vec<(&'static str, OsString)> {
    let theirs = get(PATH).map(PathBuf::from);
    let Ok(own) = std::path::absolute(vk.join(FOLDER)) else {
        return Vec::new();
    };
    let dir = theirs.as_ref().unwrap_or(&own);
    // The driver does not make the folder it is given: without it, it keeps
    // no cache and says nothing.
    if let Err(error) = std::fs::create_dir_all(dir) {
        tracing::warn!(
            folder = %dir.display(),
            %error,
            "vk: the folder for the driver's own pipeline cache cannot be made"
        );
        if theirs.is_none() {
            return Vec::new();
        }
    }
    let name = get(NAME).unwrap_or_else(|| OURS.into());
    if get(RESET).is_none_or(|v| v != "0") {
        // A folder the user has set may hold other programs' caches too.
        let only = (*dir != own).then_some(name.as_os_str());
        if remove_overgrown(dir, only, overgrown) {
            for note in WARM_NOTES {
                let _ = std::fs::remove_file(vk.join(note));
            }
        }
    }
    [
        (PATH, dir.clone().into_os_string()),
        (NAME, name),
        (SIZE, SIZE_CAP.to_string().into()),
        (RESET, "0".into()),
    ]
    .into_iter()
    .filter(|(name, _)| get(name).is_none())
    .collect()
}

/// Removes each cache in `dir` (a `.bin` and the `.toc` beside it) whose
/// `.bin` has `limit` bytes or more, so that the driver begins a new one: it
/// would never find what it adds to this one (the module docs). With `only`,
/// just the cache of that name. Whether any was removed.
fn remove_overgrown(dir: &Path, only: Option<&OsStr>, limit: u64) -> bool {
    let mut removed = false;
    each_bin(dir, &mut |bin, m| {
        if m.len() < limit || only.is_some_and(|name| bin.file_stem() != Some(name)) {
            return;
        }
        // The index first: if the `.bin` then stays (another process has it
        // open), the next start tries again.
        let gone = match std::fs::remove_file(bin.with_extension("toc")) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => std::fs::remove_file(bin),
        };
        match gone {
            Ok(()) => {
                removed = true;
                tracing::warn!(
                    file = %bin.display(),
                    bytes = m.len(),
                    "vk: the driver's pipeline cache was too large for the driver to find new \
                     pipelines in (its limit is 4 GiB), so it was removed; pipelines are compiled \
                     again as they are needed, or by a warm-up ({RESET}=0: keep it)"
                );
            }
            Err(error) => tracing::warn!(
                file = %bin.display(),
                bytes = m.len(),
                %error,
                "vk: the driver's pipeline cache is too large for the driver to find new \
                 pipelines in (its limit is 4 GiB), and could not be removed"
            ),
        }
    });
    removed
}

/// The folder [`settle`] gives the driver for pipeline folder `vk`: ours, or
/// the user's own.
pub fn folder(vk: &Path) -> PathBuf {
    std::env::var_os(PATH).map_or_else(|| vk.join(FOLDER), PathBuf::from)
}

/// The bytes the driver keeps in its folder `dir`, and when it last wrote
/// there; `None`: nothing yet. (`GLCache/<driver>/<card>/<name>.bin`, with
/// a small index beside each.)
pub fn kept_in(dir: &Path) -> Option<(u64, SystemTime)> {
    let mut out = None;
    each_bin(dir, &mut |_, m| {
        if m.len() > EMPTY {
            let at = m.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            let (bytes, last) = out.get_or_insert((0, at));
            *bytes += m.len();
            *last = at.max(*last);
        }
    });
    out
}

/// Calls `f` with every `.bin` file in the driver's folder `dir`.
fn each_bin(dir: &Path, f: &mut dyn FnMut(&Path, &std::fs::Metadata)) {
    fn walk(dir: &Path, depth: u32, f: &mut dyn FnMut(&Path, &std::fs::Metadata)) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = e.path();
            if path.is_dir() {
                if depth > 0 {
                    walk(&path, depth - 1, f);
                }
            } else if path.extension().is_some_and(|x| x == "bin")
                // (not `e.metadata()`: on Windows that is what the folder
                // last noted, and the driver holds the file open)
                && let Ok(m) = std::fs::metadata(&path)
            {
                f(&path, &m);
            }
        }
    }
    walk(dir, 3, f);
}

/// A file of the driver's with nothing in it yet is smaller than this.
const EMPTY: u64 = 256;

/// Whether the driver's own cache is in use (the module docs), for one
/// device.
pub struct DriverCache {
    /// Its folder, on NVIDIA.
    dir: Option<PathBuf>,
    keeps: AtomicBool,
    asked: AtomicU32,
}

impl DriverCache {
    /// For a card of `vendor`.
    pub fn new(vendor: u32) -> DriverCache {
        const NVIDIA: u32 = 0x10de;
        let dir = std::env::var_os(PATH)
            .filter(|_| vendor == NVIDIA)
            .map(PathBuf::from);
        let c = DriverCache {
            keeps: AtomicBool::new(false),
            asked: AtomicU32::new(0),
            dir,
        };
        c.look();
        c
    }

    /// Whether pipelines are left to the driver's cache: there is something
    /// in it. While there is not (the first pipelines of a new folder, or for
    /// good where it is switched off), it is looked at again now and then.
    pub fn keeps(&self) -> bool {
        if self.keeps.load(Ordering::Relaxed) {
            return true;
        }
        if self.dir.is_none() {
            return false;
        }
        let n = self.asked.fetch_add(1, Ordering::Relaxed);
        (n < 64 || n.is_multiple_of(256)) && self.look()
    }

    fn look(&self) -> bool {
        let keeps = self.dir.as_deref().and_then(kept_in).is_some();
        if keeps && !self.keeps.swap(true, Ordering::Relaxed) {
            tracing::info!(
                folder = %self.dir.as_deref().unwrap_or(Path::new("")).display(),
                bytes = self.bytes(),
                "vk: the driver keeps the pipelines in its own cache"
            );
        }
        keeps
    }

    /// The bytes in it.
    pub fn bytes(&self) -> u64 {
        self.dir
            .as_deref()
            .and_then(kept_in)
            .map_or(0, |(bytes, _)| bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("victory-vk-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn vk_cpu_the_drivers_cache_is_used_once_something_is_in_it() {
        let d = dir("driver-cache");
        let own = DriverCache {
            dir: Some(d.clone()),
            keeps: AtomicBool::new(false),
            asked: AtomicU32::new(0),
        };
        assert!(!own.keeps() && own.bytes() == 0);
        let files = d.join("GLCache").join("one").join("two");
        std::fs::create_dir_all(&files).unwrap();
        // Its index, or a file with only a head, is nothing.
        std::fs::write(files.join("a.toc"), [0; 5000]).unwrap();
        std::fs::write(files.join("a.bin"), [0; 32]).unwrap();
        assert!(!own.keeps() && kept_in(&d).is_none());
        std::fs::write(files.join("a.bin"), [0; 5000]).unwrap();
        std::fs::write(files.join("b.bin"), [0; 1000]).unwrap();
        assert!(own.keeps());
        assert_eq!(own.bytes(), 6000);
        // From then on without a look.
        std::fs::remove_dir_all(&d).unwrap();
        assert!(own.keeps());
    }

    /// [`prepare`] with `set` as the environment, and what it would set.
    fn prepared(vk: &Path, set: &[(&str, &OsStr)], limit: u64) -> Vec<(&'static str, OsString)> {
        let get = |n: &str| set.iter().find(|s| s.0 == n).map(|s| s.1.to_owned());
        prepare(vk, &get, limit)
    }

    /// A cache of `bytes` named `name` where the driver would keep it.
    fn cache(dir: &Path, name: &str, bytes: usize) -> (PathBuf, PathBuf) {
        let files = dir.join("GLCache").join("one").join("two");
        std::fs::create_dir_all(&files).unwrap();
        let (bin, toc) = (
            files.join(name).with_extension("bin"),
            files.join(name).with_extension("toc"),
        );
        std::fs::write(&bin, vec![0; bytes]).unwrap();
        std::fs::write(&toc, [0; 10]).unwrap();
        (bin, toc)
    }

    #[test]
    fn vk_cpu_the_driver_is_told_our_folder_and_a_size_under_4_gib() {
        let vk = dir("driver-cache-env");
        let vars = prepared(&vk, &[], OVERGROWN);
        let of = |n: &str| vars.iter().find(|v| v.0 == n).map(|v| v.1.clone());
        assert!(vk.join(FOLDER).is_dir());
        assert_eq!(of(PATH), Some(vk.join(FOLDER).into_os_string()));
        assert_eq!(of(NAME), Some(OURS.into()));
        let size: u64 = of(SIZE).unwrap().to_str().unwrap().parse().unwrap();
        assert!(size < OVERGROWN && OVERGROWN < 1 << 32);
        // A child process does not look again; the driver may clean up.
        assert_eq!(of(RESET), Some("0".into()));
        assert_eq!(of("__GL_SHADER_DISK_CACHE_SKIP_CLEANUP"), None);
        assert_eq!(vars.len(), 4);
        std::fs::remove_dir_all(&vk).unwrap();
    }

    #[test]
    fn vk_cpu_a_folder_the_user_has_set_is_made_and_kept() {
        let vk = dir("driver-cache-set");
        let theirs = vk.join("not").join("there");
        let set = [(PATH, theirs.as_os_str()), (SIZE, "5".as_ref())];
        let vars = prepared(&vk, &set, OVERGROWN);
        assert!(theirs.is_dir() && !vk.join(FOLDER).exists());
        assert!(vars.iter().all(|v| v.0 != PATH && v.0 != SIZE));
        std::fs::remove_dir_all(&vk).unwrap();
    }

    #[test]
    fn vk_cpu_an_overgrown_cache_is_removed_with_its_index() {
        let vk = dir("driver-cache-overgrown");
        let own = vk.join(FOLDER);
        let big = cache(&own, "victory", 5000);
        let small = cache(&own, "small", 4999);
        let notes = WARM_NOTES.map(|n| vk.join(n));
        for n in &notes {
            std::fs::write(n, "warmed").unwrap();
        }
        // Switched off, or under the limit: all stays.
        prepared(&vk, &[(RESET, "0".as_ref())], 5000);
        prepared(&vk, &[], 5001);
        assert!(big.0.is_file() && big.1.is_file() && notes.iter().all(|n| n.is_file()));
        prepared(&vk, &[], 5000);
        assert!(!big.0.exists() && !big.1.exists());
        assert!(small.0.is_file() && small.1.is_file());
        // Nothing is warm any more.
        assert!(notes.iter().all(|n| !n.exists()));
        std::fs::remove_dir_all(&vk).unwrap();
    }

    #[test]
    fn vk_cpu_other_programs_caches_in_a_folder_the_user_has_set_stay() {
        let vk = dir("driver-cache-shared");
        let theirs = vk.join("shared");
        let ours = cache(&theirs, "victory", 5000);
        let other = cache(&theirs, "other", 5000);
        prepared(&vk, &[(PATH, theirs.as_os_str())], 5000);
        assert!(!ours.0.exists() && !ours.1.exists());
        assert!(other.0.is_file() && other.1.is_file());
        // The name the user has set is ours too.
        let set = [(PATH, theirs.as_os_str()), (NAME, "other".as_ref())];
        prepared(&vk, &set, 5000);
        assert!(!other.0.exists() && !other.1.exists());
        std::fs::remove_dir_all(&vk).unwrap();
    }

    #[test]
    fn vk_cpu_another_vendors_card_has_no_such_cache() {
        assert!(!DriverCache::new(0x1002).keeps());
    }
}
