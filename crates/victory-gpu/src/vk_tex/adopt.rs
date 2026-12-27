//! Adopts: slots re-pointed at a texture they were not written for, once the
//! views they need exist.

use victory_mem::fxhash::FxHashMap;

use super::*;

/// vk-fix-slot-audit (run 1851: the swaps gated, still a loss at 225 s): an
/// adopt (`vkdesc::finish_texture_slot`: a slot showed the texture of a key
/// other slots waited for, as nulls) re-points every slot of the key at
/// once, writing the texture's views (made just now by the sync, a view
/// cache hit or not) into slots lists in flight read. Queued here instead
/// and re-pointed by [`Textures::adopt_step`] once everything submitted
/// after its views were made is done; the waiting slots stay null until.
///
/// By key: the sync's threads queue here from inside a page, hundreds at once
/// when textures stream in, and each looked through all that were queued with
/// the lock held.
static ADOPT_QUEUE: Mutex<Queued> = Mutex::new(Queued {
    at: None,
    list: Vec::new(),
});

/// The adopts queued, in the order they came: the key, its texture, and the
/// images kept for it.
type Adopt = (TexKey, Weak<VkTexture>, Vec<Arc<TexImage>>);

struct Queued {
    /// Where in `list` a key is (made with the first).
    at: Option<FxHashMap<TexKey, usize>>,
    list: Vec<Adopt>,
}

impl Queued {
    fn get(&mut self, key: &TexKey) -> Option<&mut Adopt> {
        let i = *self.at.as_ref()?.get(key)?;
        self.list.get_mut(i)
    }

    /// `key` is not there yet.
    fn push(&mut self, key: TexKey, t: Weak<VkTexture>, kept: Vec<Arc<TexImage>>) {
        self.at.get_or_insert_default().insert(key, self.list.len());
        self.list.push((key, t, kept));
    }

    /// Keeps `img` alive with the adopt of `key`, if there is one.
    fn keep(&mut self, key: &TexKey, img: Arc<TexImage>) -> bool {
        let Some((.., kept)) = self.get(key) else {
            return false;
        };
        if !kept.iter().any(|x| Arc::ptr_eq(x, &img)) {
            kept.push(img);
        }
        true
    }

    fn take(&mut self) -> Queued {
        Queued {
            at: self.at.take(),
            list: std::mem::take(&mut self.list),
        }
    }
}

fn adopt_queue() -> MutexGuard<'static, Queued> {
    ADOPT_QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Adopts queued, gated (a gate read for them), re-pointed.
pub(crate) static ADOPTS_QUEUED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ADOPTS_GATED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ADOPTS_REPOINTED: AtomicU64 = AtomicU64::new(0);
/// Something is queued or waiting: [`Textures::adopt_step`] has work.
static ADOPT_ANY: AtomicBool = AtomicBool::new(false);

/// `vkdesc`'s adopt: queues the re-point of `key` onto `t` (see
/// [`ADOPT_QUEUE`]). False when off (`VICTORY_VK_SWAP_VIEWS_FIRST=0`): the
/// caller re-points at once, as before.
pub(crate) fn queue_adopt(key: TexKey, t: &Arc<VkTexture>) -> bool {
    queue_adopt_keep(key, t, None)
}

/// Like [`queue_adopt`], holding an optional `keep` (`TexImage` currently still
/// shown in a deferred slot) alive until `adopt_step` completes `repoint`, so
/// `retire_image` cannot null the slot before `adopt` writes the new view.
pub(crate) fn queue_adopt_keep(
    key: TexKey,
    t: &Arc<VkTexture>,
    keep: Option<Arc<TexImage>>,
) -> bool {
    if !swap_views_first_on() {
        return false;
    }
    let mut q = adopt_queue();
    if q.get(&key).is_none() {
        q.push(key, Arc::downgrade(t), keep.into_iter().collect());
        ADOPTS_QUEUED.fetch_add(1, Relaxed);
    } else if let Some(img) = keep {
        q.keep(&key, img);
    }
    ADOPT_ANY.store(true, Release);
    true
}

/// If `key` is currently queued in `ADOPT_QUEUE` (e.g. a `repoint` just
/// requeued it under `W20A_FILL_KEPT`), attaches `keep` so the old image
/// cannot retire and null deferred slots before `adopt_step` completes.
pub(crate) fn adopt_keep_if_queued(key: TexKey, keep: &Arc<TexImage>) {
    if !ADOPT_ANY.load(Acquire) {
        return;
    }
    adopt_queue().keep(&key, keep.clone());
}

impl Textures {
    /// vk-fix-slot-audit: the adopts [`queue_adopt`] queued get their views
    /// made (or found) and a gate read after; a waiting one whose gate the
    /// card has reached is re-pointed, or gated again when its texture's
    /// image changed meanwhile, or dropped when the texture went (its slots
    /// stay waiting for the next). A key queued again while waiting starts over (its new
    /// slot's view may be newer than the gate). A title entry point, no
    /// backend lock held.
    pub(crate) fn adopt_step(&self) {
        // vk-w20a: the safe serial moves on even with no adopt waiting.
        if let Some(card) = self.card.get() {
            card.w20a_tick();
        }
        if !ADOPT_ANY.load(Acquire) {
            return;
        }
        let Some(card) = self.card.get() else {
            return;
        };
        let card: &dyn TexCard = &**card;
        let mut queued = adopt_queue().take();
        // The card is asked once a gate, with no lock held: every adopt of a
        // step has the gate read at its end, and a gate that is not reached
        // reads the timeline semaphores from the driver each time it is asked.
        let mut waiting = std::mem::take(&mut *lock(&self.adopt_wait));
        let mut gates: Vec<(GpuEpoch, bool)> = Vec::new();
        let mut due = Vec::new();
        waiting.retain_mut(|(key, weak, image, gate, kept)| {
            if queued.get(key).is_some() {
                // Queued again: it starts over.
                for img in kept.drain(..) {
                    queued.keep(key, img);
                }
                return false;
            }
            let reached = match gates.iter().find(|(g, _)| g == gate) {
                Some(&(_, r)) => r,
                None => {
                    let r = card.reached(*gate);
                    gates.push((*gate, r));
                    r
                }
            };
            if reached {
                due.push((*key, weak.clone(), *image, std::mem::take(kept)));
            }
            !reached
        });
        if !waiting.is_empty() {
            lock(&self.adopt_wait).append(&mut waiting);
        }
        // The texture's image and how many views were made now.
        let prepare = |key: TexKey, t: &Arc<VkTexture>| -> (vk::Image, usize) {
            let cur = t.texture();
            let made = card.prepare_views(
                key,
                cur.image,
                &cur.desc,
                cur.first_level,
                t.twin().is_some(),
            );
            (cur.image, made)
        };
        let mut gate_now: Vec<(TexKey, Weak<VkTexture>, vk::Image, Vec<Arc<TexImage>>)> =
            Vec::new();
        for (key, weak, kept) in queued.list {
            let Some(t) = weak.upgrade() else {
                continue;
            };
            let (image, _) = prepare(key, &t);
            gate_now.push((key, weak, image, kept));
        }
        for (key, weak, image, kept) in due {
            let Some(t) = weak.upgrade() else {
                continue;
            };
            // vk-w16b: a slot that named the key since the gate was read may
            // need a view made now: gated again, as an image change is.
            let (now, made) = prepare(key, &t);
            if now != image || made > 0 {
                gate_now.push((key, weak, now, kept));
                continue;
            }
            card.repoint(key, &t);
            ADOPTS_REPOINTED.fetch_add(1, Relaxed);
            drop(kept);
        }
        if !gate_now.is_empty() {
            let g = card.submitted();
            ADOPTS_GATED.fetch_add(gate_now.len() as u64, Relaxed);
            lock(&self.adopt_wait).extend(
                gate_now
                    .into_iter()
                    .map(|(k, w, i, kept)| (k, w, i, g, kept)),
            );
        }
        let q = adopt_queue();
        let any = !q.list.is_empty() || !lock(&self.adopt_wait).is_empty();
        ADOPT_ANY.store(any, Release);
        drop(q);
    }
}
