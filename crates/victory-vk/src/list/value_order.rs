//! Where the barrier that waited for the queued value writes goes
//! (`VICTORY_VK_VALUE_BARRIER_AFTER`, on; `=0`: ahead of them, as before).
//!
//! **Why.** A flush of queued writes ([`Recorder::flush_values`]) is a drain
//! (`ALL_COMMANDS` -> `TRANSFER`), the `vkCmdUpdateBuffer`s, which cost the card
//! next to nothing, and a barrier that shows them to their readers. What makes a
//! barrier dear is its destination. The title's barrier that flushed them used to
//! be merged into the drain, so the card made everything visible to every reader
//! ahead of the writes, and right behind them did so again.
//!
//! **What.** The drain is recorded alone, for the transfer only, and the title's
//! barrier is merged into the one behind the writes.
//!
//! **Why it is exact.** The title's barrier keeps all four of its scopes. It is
//! recorded later by nothing but the writes, which wait for the drain, so its
//! first scope still holds every command that was in it, and no command of its
//! second scope lies between the two places. The drain itself is as wide as ever
//! on its source side: a value lands after all the work before it is done and
//! its writes are available.
//!
//! [`Recorder::flush_values`]: super::Recorder

/// The switch.
#[inline]
pub(super) fn on() -> bool {
    #[cfg(test)]
    match SET.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {}
        s => return s == 2,
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::env_on("VICTORY_VK_VALUE_BARRIER_AFTER"))
}

/// A test's A/B, 0: the environment decides; 1: off; 2: on.
#[cfg(test)]
pub(super) static SET: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
