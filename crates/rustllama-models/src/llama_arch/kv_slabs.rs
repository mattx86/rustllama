//! A [`KvCache`](super::KvCache)'s per-layer host K/V slabs, behind accessors that keep
//! LAZY HOST K/V honest (see `accel::host_kv_lazy_enabled`).
//!
//! The CUDA decode step graph and prefill block may leave a token's K/V rows in the
//! device mirror they attend over, owed to these slabs, instead of draining them here.
//! Whoever reads or writes the rows on the host must first bring those down, and whoever
//! replaces or frees the slabs must tell the device to drop what it holds for them. This
//! module is separate so that the slab vector is private to it: every caller elsewhere
//! goes through an accessor that states which of those it is.

use super::KvLayer;

pub struct KvSlabs {
    layers: Vec<KvLayer>,
    /// A lazy block ran on these slabs since they were last synced: some rows may exist
    /// only in a CUDA device K/V mirror.
    pending: bool,
    /// A lazy block has run on these slabs at least once, so the device may hold
    /// bindings to their addresses: released when the content is replaced or dropped.
    ever_lazy: bool,
}

impl KvSlabs {
    pub fn new(layers: Vec<KvLayer>) -> Self {
        Self {
            layers,
            pending: false,
            ever_lazy: false,
        }
    }

    /// The slabs for a host reader or writer: rows only a device mirror holds are
    /// brought down first.
    pub fn host(&mut self) -> &mut Vec<KvLayer> {
        self.sync();
        &mut self.layers
    }

    /// The slabs for a reader holding only `&`: the owner must have synced them
    /// ([`super::KvCache::sync_host`]). Panics if rows are still owed — reading them
    /// would see rows the device has not written back.
    pub fn host_ref(&self) -> &[KvLayer] {
        assert!(
            !self.pending,
            "host K/V read while a device mirror holds rows it lacks (sync_host first)"
        );
        &self.layers
    }

    /// The slabs' layout — variant, dtype, length — for questions that do not read
    /// rows; valid while the device holds rows the host lacks.
    pub fn shape(&self) -> &[KvLayer] {
        &self.layers
    }

    /// The slabs for the CUDA device blocks that may leave rows owed to them. Call
    /// [`Self::mark_device_owed`] before handing them to such a block.
    pub(crate) fn device(&mut self) -> &mut Vec<KvLayer> {
        &mut self.layers
    }

    /// A block that may leave rows in a device mirror is about to run on these slabs
    /// (marked before the call: a block that fails part-way may have left some).
    pub(crate) fn mark_device_owed(&mut self) {
        self.pending = true;
        self.ever_lazy = true;
    }

    /// Whether every row is on the host.
    pub fn is_synced(&self) -> bool {
        !self.pending
    }

    /// Bring down every row a device mirror holds that the slabs lack.
    pub fn sync(&mut self) {
        if self.pending {
            crate::accel::cuda_kv_lazy_sync(&self.idents());
            self.pending = false;
        }
    }

    /// The content is being replaced wholesale (reset, restore of a snapshot): what the
    /// device holds for these slabs is dropped, not copied.
    pub fn discard(&mut self) {
        if self.ever_lazy {
            crate::accel::cuda_kv_lazy_forget(&self.idents());
        }
        self.pending = false;
    }

    /// The sequence kept only its first `len` positions: device rows past it are not
    /// owed any more.
    pub fn truncate_device(&mut self, len: usize) {
        if self.ever_lazy {
            crate::accel::cuda_kv_lazy_truncate(&self.idents(), len);
        }
    }

    /// Whether a lazy block has ever run on these slabs (rows past what was written on
    /// the host may never have been touched there).
    pub fn ever_lazy(&self) -> bool {
        self.ever_lazy
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// The device mirrors' names for these slabs: each plain layer's K slab base
    /// address (what the blocks bind a mirror slot to). Packed layers never lag.
    fn idents(&self) -> Vec<usize> {
        self.layers
            .iter()
            .filter_map(|l| match l {
                KvLayer::F32 { k, .. } if !k.is_empty() => Some(k.as_ptr() as usize),
                KvLayer::Half { k, .. } if !k.is_empty() => Some(k.as_ptr() as usize),
                _ => None,
            })
            .collect()
    }
}

impl Drop for KvSlabs {
    fn drop(&mut self) {
        // The device must not write back into, or trust a binding to, freed memory.
        if self.ever_lazy {
            crate::accel::cuda_kv_lazy_forget(&self.idents());
        }
    }
}

impl std::fmt::Debug for KvSlabs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.layers.iter()).finish()
    }
}
