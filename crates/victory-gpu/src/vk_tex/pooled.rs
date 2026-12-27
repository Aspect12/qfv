//! The textures on the alias pool, found for a barrier.

use std::sync::Arc;

use super::{TexImage, TexKey, Textures, VkTexture};

impl Textures {
    /// The texture of `resource` and its image, if that image is on the alias
    /// pool ([`Textures::aliased_target`]'s question).
    ///
    /// Most textures that a barrier names are not. Theirs is answered under the
    /// two read locks, without a reference taken and let go on either: these are
    /// writes to lines that every recording thread reads. (The image's lock is
    /// innermost: a swap holds it for the exchange of the pointer alone.)
    pub(crate) fn pooled(&self, resource: usize) -> Option<(Arc<VkTexture>, Arc<TexImage>)> {
        let key = TexKey::Resource(resource);
        let shard = self
            .fast_shard(&key)
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let tex = shard.get(&key)?;
        let snap =
            tex.texture_if(|i| i.place.block == victory_vk::mem::image_arena::ALIAS_BLOCK)?;
        Some((tex.clone(), snap))
    }
}
