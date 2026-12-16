//! Qwen4 device-resident DECODE (one token at a time through the device path).
//!
//! This module implements GPU-accelerated decode for Qwen4, keeping the model state
//! on the device between tokens to avoid host round trips.
//!
//! STATUS: Scaffold only — the actual device operations are not yet implemented.
//! This module currently falls back to the host forward path.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use super::{Qwen4Model, Qwen4State};
use crate::accel;

/// Whether device decode is enabled.
pub(super) fn decode_device_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| accel::env_override("RUSTLLAMA_QWEN4_DEV_DECODE").unwrap_or(true))
}

/// Per-request device state for decode (placeholder).
pub(super) struct DevDecodeState {
    _placeholder: (),
}

/// The model's device-side decode state (placeholder).
pub(super) struct Q4DevDecode {
    failed: AtomicBool,
}

impl Q4DevDecode {
    pub(super) fn new(_model: &Qwen4Model) -> Option<Self> {
        // Placeholder — would build parts from the model's layer structure.
        Some(Self {
            failed: AtomicBool::new(false),
        })
    }

    /// Run one decode token on the device.
    ///
    /// Currently returns false to fall back to host forward.
    /// Full implementation would:
    /// 1. Upload token embedding to device
    /// 2. Run through each layer's ops on device (HC mix, DeltaNet/attention, MoE)
    /// 3. Keep states on device between tokens
    /// 4. Download logits at the end
    pub(super) fn run_decode(
        &self,
        _model: &Qwen4Model,
        _st: &mut Qwen4State,
        _dev_state: &mut DevDecodeState,
        _token_id: i32,
        _pos: usize,
        _logits: Option<&mut [f32]>,
    ) -> bool {
        if self.failed.load(Ordering::Relaxed) {
            return false;
        }

        // Placeholder: fall back to host forward.
        false
    }
}

/// Initialize the device decode state for a request (placeholder).
pub(super) fn init_decode_state(_model: &Qwen4Model, _st: &mut Qwen4State) -> Option<DevDecodeState> {
    Some(DevDecodeState { _placeholder: () })
}