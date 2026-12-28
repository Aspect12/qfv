//! The pipelines that crash or hang the driver (`vk/warm-bad.txt` in the
//! pipeline folder): `victory warm` finds them in a child process, and a run
//! must not make them either, for there the crash is the game's.
//!
//! Issues #10 and #20: the warm had found the compute shaders that end in a
//! null read in `nvgpucomp64.dll` (drivers 572.90, 610.47 and 617.42; 621.40
//! makes all of them), and only the warm read the list. The title creates
//! every compute pipeline at its start, so the game crashed seconds in on
//! the shaders the warm had just left out.
//!
//! **Each entry says what it was found with**: the warm's identity
//! (`warm_stamp`: exe, translation, switches, card) and the card's line,
//! which has the driver's version.
//! - A warm leaves out what was found by its own identity, and makes the
//!   others again: a new build or driver may do better. What passes is taken
//!   off the list when the warm ends ([`retested`]).
//! - A run leaves out every compute shader found on this card and driver
//!   ([`refuses`]), whatever the build: until a warm has tried it again, the
//!   safe answer is no. Another driver's entries mean nothing to it.
//!
//! Only compute: a run makes a graphics pipeline from libraries first, which
//! is not the compile a warm's `g` record crashed on.

use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The list's file, in the pipeline folder's `vk` folder.
pub const BAD_FILE: &str = "warm-bad.txt";

const HEAD: &str = "\
# Pipelines a child `victory warm` crashed or hung on. A warm of the same build and driver leaves them out,
# and so does the game on the same driver; after an update of either, the next full warm tries them again.
";
const FOUND_BY: &str = "# found-by ";
const CARD: &str = "# card ";

/// A record of the list and what it was found with (empty: an older build
/// wrote it and did not say).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Entry {
    pub record: String,
    /// The warm identity's fingerprint.
    pub found_by: String,
    /// The card's line (`warm_stamp`'s `card` part).
    pub card: String,
}

pub fn path(dir: &Path) -> PathBuf {
    dir.join("vk").join(BAD_FILE)
}

/// The entries of `text`: a `found-by` or `card` line goes for the records
/// after it.
pub fn parse(text: &str) -> Vec<Entry> {
    let mut at = Entry::default();
    let mut out = Vec::new();
    for line in text.lines().map(str::trim_end) {
        if let Some(v) = line.strip_prefix(FOUND_BY) {
            // (a card line follows, if the card was known)
            (at.found_by, at.card) = (v.to_owned(), String::new());
        } else if let Some(v) = line.strip_prefix(CARD) {
            at.card = v.to_owned();
        } else if !line.is_empty() && !line.starts_with('#') {
            out.push(Entry {
                record: line.to_owned(),
                ..at.clone()
            });
        }
    }
    out
}

/// The entries in pipeline folder `dir`.
pub fn read(dir: &Path) -> Vec<Entry> {
    parse(&std::fs::read_to_string(path(dir)).unwrap_or_default())
}

/// The records a warm of identity `found_by` leaves out.
pub fn left_out(dir: &Path, found_by: &str) -> HashSet<String> {
    let all = read(dir).into_iter();
    all.filter(|e| e.found_by == found_by)
        .map(|e| e.record)
        .collect()
}

/// Adds `record`, which a warm of `found_by` on `card` ended on (`why`).
pub fn add(dir: &Path, record: &str, found_by: &str, card: &str, why: &str) -> io::Result<()> {
    use std::io::Write as _;
    let path = path(dir);
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let head = if path.exists() { "" } else { HEAD };
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    // One write: a game that reads beside it sees all of an entry.
    f.write_all(format!("{head}{FOUND_BY}{found_by}\n{CARD}{card}\n# {why}\n{record}\n").as_bytes())
}

/// A warm of `found_by` has made every record of `queue`: the entries other
/// warms had for them are taken off the list. How many went.
pub fn retested(dir: &Path, queue: &[String], found_by: &str) -> io::Result<usize> {
    let all = read(dir);
    let made: HashSet<&str> = queue.iter().map(String::as_str).collect();
    let (gone, kept): (Vec<&Entry>, Vec<&Entry>) = all
        .iter()
        .partition(|e| e.found_by != found_by && made.contains(e.record.as_str()));
    if gone.is_empty() {
        return Ok(0);
    }
    if kept.is_empty() {
        std::fs::remove_file(path(dir))?;
        return Ok(gone.len());
    }
    let mut text = HEAD.to_owned();
    for e in kept {
        // (nothing said stays nothing said: an empty value)
        text.push_str(&format!(
            "{FOUND_BY}{}\n{CARD}{}\n{}\n",
            e.found_by, e.card, e.record
        ));
    }
    super::cache_dir::write_atomically(&path(dir), text.as_bytes())?;
    Ok(gone.len())
}

/// The compute shaders (container hashes) of `entries` a run on `card` must
/// not make. An entry that does not say its card has that of the last warm
/// (`warmed_on`, the stamp's).
fn refused_on(entries: &[Entry], card: &str, warmed_on: &str) -> HashSet<String> {
    let of = |e: &Entry| match e.card.as_str() {
        "" => warmed_on == card,
        c => c == card,
    };
    let bad = entries.iter().filter(|e| of(e));
    bad.filter_map(|e| e.record.strip_prefix("c\tcompute:"))
        .map(str::to_owned)
        .collect()
}

/// Whether a run leaves the known bad out: on unless
/// `VICTORY_VK_SKIP_BAD=0`.
fn on(v: Option<&str>) -> bool {
    v.is_none_or(|v| v.trim() != "0")
}

/// What this run leaves out, read once.
fn load() -> HashSet<String> {
    let Some(dir) = super::cache_dir::dir() else {
        return HashSet::new();
    };
    let entries = read(dir);
    // The usual run has no list: it does not ask for the card either.
    if entries.is_empty() || !on(std::env::var("VICTORY_VK_SKIP_BAD").ok().as_deref()) {
        return HashSet::new();
    }
    let card = super::warm_stamp::card();
    let stamp = super::warm_stamp::read(dir);
    let warmed_on = stamp.as_ref().map_or("", |s| s.identity.get("card"));
    let refused = refused_on(&entries, &card, warmed_on);
    tracing::warn!(
        listed = entries.len(),
        left_out = refused.len(),
        list = %path(dir).display(),
        "vk: compute shaders that crash this driver are left out, and what they draw is missing; a newer driver may make them (VICTORY_VK_SKIP_BAD=0: made all the same)"
    );
    refused
}

#[cfg(test)]
thread_local! {
    /// Tests: shaders refused on this thread, beside the list's.
    pub(crate) static TEST: std::cell::RefCell<HashSet<String>> = std::cell::RefCell::default();
}

/// Why a run must not make the compute pipeline of container `hash`: a warm
/// on this driver crashed or hung on it.
pub(crate) fn refuses(hash: &str) -> Option<String> {
    static REFUSED: OnceLock<HashSet<String>> = OnceLock::new();
    #[cfg(test)]
    let test = TEST.with_borrow(|t| t.contains(hash));
    #[cfg(not(test))]
    let test = false;
    (test || REFUSED.get_or_init(load).contains(hash))
        .then(|| format!("compute {hash} crashes this driver's compiler ({BAD_FILE})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = "c\tcompute:00000000000000aa";
    const B: &str = "c\tcompute:00000000000000bb";
    const OLD: &str = "card 1 driver 0x1";
    const NEW: &str = "card 1 driver 0x2";

    struct Dir(PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn dir(tag: &str) -> Dir {
        let name = format!("victory-warm-bad-{tag}-{}", std::process::id());
        let d = std::env::temp_dir().join(name);
        let _ = std::fs::remove_dir_all(&d);
        Dir(d)
    }
    fn set(hashes: &[&str]) -> HashSet<String> {
        hashes.iter().map(|h| (*h).to_owned()).collect()
    }

    #[test]
    fn an_entry_keeps_what_it_was_found_with() {
        let d = dir("round");
        assert!(read(&d.0).is_empty());
        add(&d.0, A, "warm1", OLD, "a child crashed").unwrap();
        add(&d.0, B, "warm2", NEW, "a child hung").unwrap();
        let entry = |record: &str, found_by: &str, card: &str| Entry {
            record: record.into(),
            found_by: found_by.into(),
            card: card.into(),
        };
        let want = [entry(A, "warm1", OLD), entry(B, "warm2", NEW)];
        assert_eq!(read(&d.0), want);
        assert_eq!(left_out(&d.0, "warm1"), set(&[A]));
        assert!(left_out(&d.0, "warm3").is_empty());
    }

    #[test]
    fn a_run_refuses_this_drivers_and_no_other() {
        let d = dir("run");
        add(&d.0, A, "warm1", OLD, "crashed").unwrap();
        add(&d.0, B, "warm2", NEW, "crashed").unwrap();
        add(&d.0, "g\tvertex:00000000000000cc", "warm2", NEW, "crashed").unwrap();
        let all = read(&d.0);
        // Whatever build found it, and only compute.
        assert_eq!(refused_on(&all, OLD, ""), set(&["00000000000000aa"]));
        assert_eq!(refused_on(&all, NEW, ""), set(&["00000000000000bb"]));
        assert!(refused_on(&all, "card 1 driver 0x3", "").is_empty());
    }

    /// The list as v0.4.1 wrote it (issue #10's, line for line; its lines
    /// end either way).
    #[test]
    fn an_older_builds_list_goes_by_the_stamps_card() {
        let text = "# Records a child `victory warm` crashed or hung on; every later warm leaves them out.\n\
                    # Delete this file to try them again (after a driver update, say).\n\
                    # a child warm ended with exit code: 0xc0000005\r\n\
                    c\tcompute:00000000000000aa\r\n";
        let all = parse(text);
        assert_eq!(all.len(), 1);
        assert_eq!((&*all[0].record, &*all[0].card), (A, ""));
        assert_eq!(refused_on(&all, OLD, OLD), set(&["00000000000000aa"]));
        assert!(refused_on(&all, NEW, OLD).is_empty());
        assert!(refused_on(&all, OLD, "").is_empty());
    }

    #[test]
    fn what_another_warm_made_goes_off_the_list() {
        let d = dir("retest");
        let queue = [A.to_owned(), B.to_owned()];
        assert_eq!(retested(&d.0, &queue, "warm2").unwrap(), 0);
        add(&d.0, A, "warm1", OLD, "crashed").unwrap();
        add(&d.0, B, "warm1", OLD, "crashed").unwrap();
        // The new warm crashed on B again, and passed A.
        add(&d.0, B, "warm2", NEW, "crashed").unwrap();
        // A warm of a shorter list says nothing of A.
        assert_eq!(retested(&d.0, &queue[1..], "warm2").unwrap(), 1);
        assert_eq!(read(&d.0).len(), 2);
        assert_eq!(retested(&d.0, &queue, "warm2").unwrap(), 1);
        let left = read(&d.0);
        assert_eq!(left.len(), 1);
        assert_eq!((&*left[0].record, &*left[0].card), (B, NEW));
        // And on to a driver that makes both: no list.
        assert_eq!(retested(&d.0, &queue, "warm3").unwrap(), 1);
        assert!(!path(&d.0).exists());
    }

    #[test]
    fn the_switch_is_on_unless_0() {
        assert!(on(None) && on(Some("1")) && on(Some("")));
        assert!(!on(Some("0")) && !on(Some(" 0 ")));
    }
}
