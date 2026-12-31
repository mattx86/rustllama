// Heat-based MoE expert tier policy — the swap planner.
//
// Ported from Strata's `ink_expert_policy.hpp` (the Qwen engine's adaptive tier):
// which experts hold a VRAM slot is decided from how often the router picks them,
// with decayed usage counts and a heat-threshold swap rule. Pure host code — no
// GPU — so it is unit-testable without a card and shared by every backend that
// runs a tier.
//
// THE ALGORITHM (Strata ink_expert_policy.hpp):
//   * every routed expert adds 1.0 to its usage each time it fires;
//   * a round (the caller runs one every few tokens) looks at the experts that are
//     NOT resident and have usage >= usage_floor, hottest first, and swaps each with
//     the coldest resident slot as long as usage(in) > usage(out) + min_gain;
//   * at most swaps_cap swaps per round (dampened for a tiny cache: fewer when a
//     smaller share of experts is resident — anti-PCIe-thrashing);
//   * the pinned experts (the top share of the starting order) never move;
//   * after a round all usage is multiplied by `decay`.
//
// A round only PLANS: it returns the swaps and updates its own picture of what is
// resident. The caller copies the bytes and flips the expert table LATER, between
// tokens — never inside one (every pass of a token must see the same experts).
//
// Qwen4 note: its forward runs each layer ONCE per token (no 3-pass middle layers),
// so there is no per-layer pass multiplier here — usage += 1.0 per routing, full stop.

/// Tunable constants for the swap policy. Defaults mirror Strata's
/// `InkExpertPolicyCfg` (decay 0.7, min_gain 1.5, usage_floor 2.0, swaps_cap 96,
/// pin_frac 0.25).
#[derive(Debug, Clone)]
pub struct HeatTierCfg {
    /// Multiply every usage count by this after each round (forgets old routing).
    pub decay: f32,
    /// A candidate must beat the expert it replaces by more than this to swap in.
    pub min_gain: f32,
    /// A non-resident expert only becomes a swap candidate at/above this usage.
    pub usage_floor: f32,
    /// Maximum swaps planned per round (before the tiny-cache dampening).
    pub swaps_cap: usize,
    /// Share of the starting order that is pinned (never evicted), 0..=0.75.
    pub pin_frac: f32,
}

impl Default for HeatTierCfg {
    fn default() -> Self {
        Self {
            decay: 0.7,
            min_gain: 1.5,
            usage_floor: 2.0,
            swaps_cap: 96,
            pin_frac: 0.25,
        }
    }
}

/// One planned swap: put `in_key` into `slot`, evicting whatever held it (`out_key`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Swap {
    /// The expert that gets the slot (layer * experts_per_layer + id, or a key the
    /// caller maps to (layer, expert)).
    pub in_key: usize,
    /// The expert that loses the slot (`usize::MAX` when the slot was empty).
    pub out_key: usize,
    /// The slot index whose owner changes.
    pub slot: usize,
}

/// State of one expert relative to the tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpertState {
    /// Not resident (host RAM / GGUF).
    Out,
    /// Resident and pinned — never evicted.
    Pinned,
    /// Resident in a movable slot.
    Slot,
}

/// The heat-tier swap planner. Tracks per-expert usage counts and, each round,
/// plans which non-resident experts to promote into which resident slots to evict.
///
/// Keys are opaque `usize` (the caller encodes `(layer, expert)` however it likes —
/// e.g. `layer * n_experts + expert`). The planner itself is key-agnostic.
pub struct HeatTierPolicy {
    cfg: HeatTierCfg,
    /// Decayed usage count per key.
    use_: Vec<f32>,
    /// Residency state per key.
    state_: Vec<ExpertState>,
    /// Which slot (0..n_slots) holds each resident key; -1 for non-resident.
    slot_of: Vec<i64>,
    /// Which key owns each slot; `usize::MAX` for empty, `i64` sentinel handled via
    /// a separate `slot_owner` of Option-like encoding. We store the owner key or
    /// usize::MAX for empty.
    owner: Vec<usize>,
    /// Per-slot liveness (a slot whose VRAM was given up is switched off until it
    /// comes back). 0 = off, 1 = alive.
    alive: Vec<u8>,
    n_pinned: usize,
}

impl HeatTierPolicy {
    /// Create a planner for `n_keys` experts with `slot_owner` describing the
    /// initially-resident layout (-1 / usize::MAX = empty slot). `pinned` are the
    /// keys that start resident and never move.
    pub fn init(
        n_keys: usize,
        pinned: &[usize],
        slot_owner: &[usize],
        cfg: HeatTierCfg,
    ) -> Self {
        let mut use_ = vec![0.0f32; n_keys];
        let mut state_ = vec![ExpertState::Out; n_keys];
        let mut slot_of = vec![-1i64; n_keys];
        let mut owner = slot_owner.to_vec();
        let mut alive = vec![1u8; owner.len()];
        let mut n_pinned = 0usize;

        // Mark pinned keys (only those not already placed in a slot).
        for &k in pinned {
            if k < n_keys && state_[k] == ExpertState::Out {
                state_[k] = ExpertState::Pinned;
                n_pinned += 1;
            }
        }
        // Mark slot-owning keys as resident in their slot.
        for s in 0..owner.len() {
            let k = owner[s];
            if k != usize::MAX && k < n_keys && state_[k] == ExpertState::Out {
                state_[k] = ExpertState::Slot;
                slot_of[k] = s as i64;
            } else if k == usize::MAX {
                // empty slot: leave owner as MAX
            } else {
                // a key already pinned but also listed in a slot: keep it pinned,
                // clear the slot ownership so it isn't double-counted.
                owner[s] = usize::MAX;
            }
        }

        Self {
            cfg,
            use_,
            state_,
            slot_of,
            owner,
            alive,
            n_pinned,
        }
    }

    /// How many of the first `resident` experts of a starting order to pin:
    /// `pin_frac` of the card, at least one when there is a card. (Strata
    /// `InkExpertPolicy::pin_count`, clamped to 0.75.)
    pub fn pin_count(resident: usize, pin_frac: f32) -> usize {
        if resident == 0 {
            return 0;
        }
        let frac = pin_frac.clamp(0.0, 0.75) as f64;
        let n = (resident as f64 * frac) as usize;
        n.max(1)
    }

    /// Swap cap for a card holding `resident` of `total` experts (Strata
    /// `ink_policy_swaps_cap`: tiny caches move little per round).
    pub fn swaps_cap(resident: usize, total: usize, base_cap: usize) -> usize {
        if total == 0 {
            return 0;
        }
        let frac = resident as f64 / total as f64;
        if frac < 0.125 {
            base_cap.min(16)
        } else if frac < 0.25 {
            base_cap.min(32)
        } else {
            base_cap
        }
    }

    /// A slot whose VRAM the card gives up (K/V grew into it) is switched off: its
    /// expert goes Out and no round puts anything there until `revive_slot`. Returns
    /// the evicted key (or usize::MAX if the slot was empty).
    pub fn kill_slot(&mut self, s: usize) -> usize {
        if s >= self.owner.len() || self.alive[s] == 0 {
            return usize::MAX;
        }
        let k = self.owner[s];
        if k != usize::MAX {
            self.state_[k] = ExpertState::Out;
            self.slot_of[k] = -1;
        }
        self.owner[s] = usize::MAX;
        self.alive[s] = 0;
        k
    }

    /// Re-enable a slot whose memory came back (starts empty; rounds refill it).
    pub fn revive_slot(&mut self, s: usize) {
        if s < self.alive.len() {
            self.alive[s] = 1;
        }
    }

    pub fn slot_alive(&self, s: usize) -> bool {
        s < self.alive.len() && self.alive[s] != 0
    }

    pub fn n_alive_slots(&self) -> usize {
        self.alive.iter().filter(|&&a| a != 0).count()
    }

    /// Is `key` currently resident (in any state but Out)?
    pub fn resident(&self, key: usize) -> bool {
        key < self.state_.len() && self.state_[key] != ExpertState::Out
    }

    pub fn slot_of(&self, key: usize) -> i64 {
        if key < self.slot_of.len() {
            self.slot_of[key]
        } else {
            -1
        }
    }

    pub fn n_slots(&self) -> usize {
        self.owner.len()
    }

    /// Resident count = pinned + slot-owning.
    pub fn n_resident(&self) -> usize {
        let mut n = self.n_pinned;
        for &k in &self.owner {
            if k != usize::MAX {
                n += 1;
            }
        }
        n
    }

    pub fn usage(&self, key: usize) -> f32 {
        if key < self.use_.len() {
            self.use_[key]
        } else {
            0.0
        }
    }

    /// Record that `key` was routed this token: add `w` (default 1.0) to its usage.
    pub fn add_use(&mut self, key: usize, w: f32) {
        if key < self.use_.len() {
            self.use_[key] += w;
        }
    }

    /// Add a whole count array (e.g. counters copied back from the device).
    pub fn add_counts(&mut self, c: &[f32]) {
        for (i, &v) in c.iter().enumerate() {
            if i < self.use_.len() {
                self.use_[i] += v;
            }
        }
    }

    /// One round: plan the swaps and decay the usage. The resident picture is
    /// updated at once (so a second round in the same tick sees the new layout).
    /// Returns the planned swaps for the caller to execute between tokens.
    pub fn round(&mut self) -> Vec<Swap> {
        let mut out = Vec::new();
        let cap = HeatTierPolicy::swaps_cap(self.n_resident(), self.use_.len(), self.cfg.swaps_cap);
        if cap > 0 && !self.owner.is_empty() {
            // Candidates: non-resident with usage >= floor, hottest first.
            let mut cand: Vec<usize> = Vec::new();
            for k in 0..self.use_.len() {
                if self.state_[k] == ExpertState::Out && self.use_[k] >= self.cfg.usage_floor {
                    cand.push(k);
                }
            }
            // Stable sort descending by usage (ties keep key order).
            cand.sort_by(|a, b| {
                self.use_[*b]
                    .partial_cmp(&self.use_[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            // Targets: alive slots, coldest first (empty counts as usage -1).
            let mut slots: Vec<usize> = Vec::new();
            for s in 0..self.owner.len() {
                if self.alive[s] != 0 {
                    slots.push(s);
                }
            }
            let slot_use = |s: usize| -> f32 {
                let k = self.owner[s];
                if k == usize::MAX {
                    -1.0
                } else {
                    self.use_[k]
                }
            };
            slots.sort_by(|a, b| {
                slot_use(*a)
                    .partial_cmp(&slot_use(*b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut si = 0usize;
            for &c in &cand {
                if out.len() >= cap || si >= slots.len() {
                    break;
                }
                let s = slots[si];
                let v = self.owner[s];
                // Only swap if the candidate beats the current owner by min_gain.
                // (Both lists are sorted, so a failure here means nothing further
                // can win either — but an empty slot always accepts.)
                if v != usize::MAX && !(self.use_[c] > self.use_[v] + self.cfg.min_gain) {
                    break;
                }
                out.push(Swap {
                    in_key: c,
                    out_key: if v == usize::MAX { usize::MAX } else { v },
                    slot: s,
                });
                // Update the resident picture immediately.
                if v != usize::MAX {
                    self.state_[v] = ExpertState::Out;
                    self.slot_of[v] = -1;
                }
                self.state_[c] = ExpertState::Slot;
                self.slot_of[c] = s as i64;
                self.owner[s] = c;
                si += 1;
            }
        }
        // Decay all usage.
        for u in self.use_.iter_mut() {
            *u *= self.cfg.decay;
        }
        out
    }
}

/// Per-model state for the heat-based expert tier. Holds one [`HeatTierPolicy`]
/// per host-expert layer, plus the device-resident tensors for promoted experts
/// and a token counter to decide when to run a round. Interior-mutable so the
/// model's `&self` forward can record routing without `&mut self`.
pub struct HeatTierState {
    /// One policy per host-expert layer (indexed by layer number). Mutex-wrapped
    /// because `moe()` takes `&self` but needs to mutate usage counts.
    policies: std::sync::Mutex<Vec<Option<HeatTierPolicy>>>,
    /// Device-resident tensors for promoted experts: (layer, expert_idx) -> (gate, up, down).
    /// When present, the dispatch uses these instead of the host tensor views.
    promoted: std::sync::Mutex<std::collections::HashMap<(usize, usize), (rustllama_tensor::Tensor, Option<rustllama_tensor::Tensor>, rustllama_tensor::Tensor)>>,
    /// Token counter: run a round every `round_interval` tokens.
    token_count: std::sync::atomic::AtomicU64,
    /// How often to run a swap round (in tokens). Strata uses 4.
    round_interval: u64,
    /// The CUDA device each host-expert layer's plan assigns (for multi-GPU promotion).
    /// None = single GPU or no plan; defaults to device 0.
    layer_devices: Vec<Option<u32>>,
}

impl HeatTierState {
    /// Create a new heat tier state for `n_layers` layers, with policies initialized
    /// for the host-expert layers. `slot_owner` describes the initial VRAM layout
    /// per layer (-1 / usize::MAX = empty slot).
    pub fn new(
        n_layers: usize,
        host_experts: &[bool],
        cfg: HeatTierCfg,
        round_interval: u64,
        layer_devices: Vec<Option<u32>>,
    ) -> Self {
        let mut policies = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            policies.push(None);
        }
        for (li, &is_host) in host_experts.iter().enumerate() {
            if is_host {
                // Initialize with empty slots (all experts start non-resident).
                // The caller can pre-populate slot_owner if some experts are already promoted.
                let n_keys = 256; // Qwen4 has 256 experts per layer
                let pinned: Vec<usize> = vec![]; // No pinning initially
                let slot_owner: Vec<usize> = vec![usize::MAX; 16]; // 16 slots per layer (tunable)
                policies[li] = Some(HeatTierPolicy::init(n_keys, &pinned, &slot_owner, cfg.clone()));
            }
        }
        Self {
            policies: std::sync::Mutex::new(policies),
            promoted: std::sync::Mutex::new(std::collections::HashMap::new()),
            token_count: std::sync::atomic::AtomicU64::new(0),
            round_interval,
            layer_devices,
        }
    }

    /// Record that expert `e` in layer `li` was routed this token.
    pub fn add_use(&self, li: usize, e: usize) {
        if let Ok(mut policies) = self.policies.lock() {
            if let Some(ref mut p) = policies[li] {
                p.add_use(e, 1.0);
            }
        }
    }

    /// Check if we should run a round (every `round_interval` tokens).
    pub fn should_round(&self) -> bool {
        let count = self.token_count.load(std::sync::atomic::Ordering::Relaxed);
        count % self.round_interval == 0 && count > 0
    }

    /// Increment the token counter.
    pub fn tick(&self) {
        self.token_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Run a swap round for all host-expert layers. Returns the planned swaps
    /// so the caller can execute them (upload/demote) between tokens.
    pub fn round(&self) -> Vec<(usize, crate::expert_heat::Swap)> {
        let mut out = Vec::new();
        if let Ok(mut policies) = self.policies.lock() {
            for (li, policy) in policies.iter_mut().enumerate() {
                if let Some(ref mut p) = policy {
                    let swaps = p.round();
                    for swap in swaps {
                        out.push((li, swap));
                    }
                }
            }
        }
        out
    }

    /// Get the device-resident tensors for a promoted expert, if any.
    pub fn get_promoted(&self, li: usize, e: usize) -> Option<(rustllama_tensor::Tensor, Option<rustllama_tensor::Tensor>, rustllama_tensor::Tensor)> {
        self.promoted.lock().unwrap().get(&(li, e)).cloned()
    }

    /// Store device-resident tensors for a promoted expert.
    pub fn set_promoted(&self, li: usize, e: usize, gate: rustllama_tensor::Tensor, up: Option<rustllama_tensor::Tensor>, down: rustllama_tensor::Tensor) {
        self.promoted.lock().unwrap().insert((li, e), (gate, up, down));
    }

    /// Remove the device-resident tensors for an expert (demotion).
    pub fn remove_promoted(&self, li: usize, e: usize) {
        self.promoted.lock().unwrap().remove(&(li, e));
    }

    /// Get the CUDA device for a layer's promotion target.
    pub fn layer_device(&self, li: usize) -> u32 {
        self.layer_devices.get(li).and_then(|&d| d).unwrap_or(0)
    }

    /// Current token count (for diagnostics).
    pub fn token_count(&self) -> u64 {
        self.token_count.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> HeatTierCfg {
        HeatTierCfg::default()
    }

    #[test]
    fn pin_count_clamps_and_minimums() {
        assert_eq!(HeatTierPolicy::pin_count(0, 0.25), 0);
        assert_eq!(HeatTierPolicy::pin_count(10, 0.25), 2); // 10*0.25 = 2.5 -> 2
        assert_eq!(HeatTierPolicy::pin_count(4, 0.25), 1); // at least one
        assert_eq!(HeatTierPolicy::pin_count(100, 0.9), 75); // clamped to 0.75
    }

    #[test]
    fn swaps_cap_dampens_tiny_caches() {
        // Matches Strata ink_policy_swaps_cap exactly (no zero-resident special case):
        // frac < 0.125 -> min(base,16), frac < 0.25 -> min(base,32), else base.
        assert_eq!(HeatTierPolicy::swaps_cap(0, 100, 96), 16); // frac 0 < 0.125
        assert_eq!(HeatTierPolicy::swaps_cap(10, 100, 96), 16); // <12.5%
        assert_eq!(HeatTierPolicy::swaps_cap(20, 100, 96), 32); // <25%
        assert_eq!(HeatTierPolicy::swaps_cap(50, 100, 96), 96); // >=25%
        assert_eq!(HeatTierPolicy::swaps_cap(5, 1000, 96), 16); // Strata test case
    }

    #[test]
    fn empty_tier_round_is_noop() {
        // 4 keys, no slots, nothing resident.
        let mut p = HeatTierPolicy::init(4, &[], &[], cfg());
        p.add_use(0, 10.0);
        p.add_use(1, 10.0);
        let swaps = p.round();
        assert!(swaps.is_empty());
    }

    #[test]
    fn promotes_hot_expert_into_empty_slot() {
        // 4 keys, 2 empty slots. Expert 0 is hot (usage 5 >= floor 2).
        let mut p = HeatTierPolicy::init(4, &[], &[usize::MAX, usize::MAX], cfg());
        p.add_use(0, 5.0);
        let swaps = p.round();
        assert_eq!(swaps.len(), 1);
        assert_eq!(swaps[0].in_key, 0);
        assert_eq!(swaps[0].out_key, usize::MAX); // empty slot
        assert!(p.resident(0));
    }

    #[test]
    fn cold_expert_below_floor_is_not_promoted() {
        // usage 1.0 < floor 2.0 -> not a candidate.
        let mut p = HeatTierPolicy::init(4, &[], &[usize::MAX], cfg());
        p.add_use(0, 1.0);
        let swaps = p.round();
        assert!(swaps.is_empty());
    }

    #[test]
    fn swap_requires_min_gain_over_current_owner() {
        // Slot holds key 0 (usage 5). Key 1 has usage 6 -> gain 1 < min_gain 1.5,
        // so NO swap. Key 2 has usage 7 -> gain 2 > 1.5, swaps.
        let mut p = HeatTierPolicy::init(3, &[], &[0], cfg());
        p.add_use(0, 5.0);
        p.add_use(1, 6.0);
        p.add_use(2, 7.0);
        let swaps = p.round();
        // Only key 2 should swap in (key 1 fails min_gain and breaks the loop).
        assert_eq!(swaps.len(), 1);
        assert_eq!(swaps[0].in_key, 2);
        assert_eq!(swaps[0].out_key, 0);
        assert!(!p.resident(0));
        assert!(p.resident(2));
    }

    #[test]
    fn decay_reduces_usage_after_round() {
        let mut p = HeatTierPolicy::init(4, &[], &[usize::MAX], cfg());
        p.add_use(0, 10.0);
        p.round();
        // 10 * 0.7 = 7
        assert!((p.usage(0) - 7.0).abs() < 1e-4);
    }

    #[test]
    fn pinned_expert_never_evicted() {
        // Key 0 is pinned (never moves); key 1 is hot and non-resident.
        // The round must not evict the pinned key — it has no slot to swap into.
        let mut p = HeatTierPolicy::init(2, &[0], &[usize::MAX], cfg());
        p.add_use(0, 10.0); // pinned, high usage (but not in a slot)
        p.add_use(1, 100.0); // hot candidate
        // Slot is empty and alive -> key 1 goes there; pinned key 0 stays put.
        let swaps = p.round();
        assert_eq!(swaps.len(), 1);
        assert_eq!(swaps[0].in_key, 1);
        assert!(p.resident(0)); // pinned, still resident
        assert!(p.resident(1)); // promoted into the slot
    }

    #[test]
    fn kill_slot_evicts_and_blocks_until_revive() {
        let mut p = HeatTierPolicy::init(3, &[], &[0, usize::MAX], cfg());
        p.add_use(0, 5.0);
        assert!(p.resident(0));
        let evicted = p.kill_slot(0);
        assert_eq!(evicted, 0);
        assert!(!p.resident(0));
        assert!(!p.slot_alive(0));
        // A round cannot refill the dead slot.
        p.add_use(1, 10.0);
        let swaps = p.round();
        // slot 1 is empty and alive -> key 1 goes there; slot 0 stays dead.
        assert_eq!(swaps.len(), 1);
        assert_ne!(swaps[0].slot, 0);
        p.revive_slot(0);
        assert!(p.slot_alive(0));
    }

    #[test]
    fn swap_cap_limits_swaps_per_round() {
        // 8 keys, 2 resident slots both occupied by cold experts, 6 hot candidates.
        // cap for resident=2/total=8 = 25% -> min(96,32)=32, but only 2 slots.
        let mut p = HeatTierPolicy::init(8, &[], &[0, 1], cfg());
        p.add_use(0, 1.0);
        p.add_use(1, 1.0);
        for k in 2..8 {
            p.add_use(k, 100.0);
        }
        let swaps = p.round();
        // Only 2 slots available -> at most 2 swaps.
        assert!(swaps.len() <= 2);
    }
}