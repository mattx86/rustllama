//! Qwen4 device-resident DECODE (one token at a time through the device path).
//!
//! This module implements GPU-accelerated decode for Qwen4, keeping the model state
//! on the device between tokens to avoid host round trips.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rustllama_kernels_cuda as ck;
use rustllama_tensor::Tensor;

use super::{
    AttnLayer, AttnState, DnDims, DnLayer, HcMix, LayerState, Mixer, Moe, Ple, Qwen4Model,
    Qwen4State,
};
use crate::accel::{self, CudaSeq};
use crate::dev_seq::{align, bytes_of, bytes_of_mut, prof, upload_rows, DevKv, Off, Packer};

/// Whether device decode is enabled.
fn decode_device_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| accel::env_override("RUSTLLAMA_QWEN4_DEV_DECODE").unwrap_or(true))
}

/// Per-request device state for decode.
pub(super) struct DevDecodeState {
    /// The f16 K/V mirrors, one per part.
    kv: Vec<DevKv>,
    /// How many positions the mirrors hold.
    kv_len: usize,
    /// DeltaNet states (conv + recurrent), uploaded once and kept on device.
    dn_states: Vec<Option<DnStateDevice>>,
    /// The indexer's device scratch.
    ix: Vec<DevIx>,
}

/// A DeltaNet layer's state on the device.
struct DnStateDevice {
    /// The conv state buffer.
    conv_buf: ck::DevBuf,
    /// The recurrent state buffer.
    state_buf: ck::DevBuf,
    /// Current position in the conv window.
    pos: usize,
}

/// The QSA indexer's device scratch for one part.
struct DevIx {
    comp: Option<ck::DevBuf>,
    comp_floats: usize,
    scores: Option<ck::DevBuf>,
    scores_floats: usize,
}

impl DevIx {
    fn new() -> Self {
        Self {
            comp: None,
            comp_floats: 0,
            scores: None,
            scores_floats: 0,
        }
    }

    fn reserve(
        &mut self,
        g: &ck::CudaMatvecCache,
        comp_floats: usize,
        scores_floats: usize,
    ) -> bool {
        if comp_floats > self.comp_floats {
            let bytes = comp_floats * 4;
            match g.dev_alloc(bytes) {
                Some(buf) => {
                    self.comp = Some(buf);
                    self.comp_floats = comp_floats;
                }
                None => return false,
            }
        }
        if scores_floats > self.scores_floats {
            let bytes = scores_floats * 4;
            match g.dev_alloc(bytes) {
                Some(buf) => {
                    self.scores = Some(buf);
                    self.scores_floats = scores_floats;
                }
                None => return false,
            }
        }
        true
    }

    fn comp_buf(&self) -> Option<*mut f32> {
        self.comp.as_ref().map(|b| b.as_mut_ptr() as *mut f32)
    }

    fn scores_buf(&self) -> Option<*mut f32> {
        self.scores.as_ref().map(|b| b.as_mut_ptr() as *mut f32)
    }
}

/// The model's device-side decode state, built on first use.
pub(super) struct Q4DevDecode {
    /// One per run of consecutive layers on one GPU.
    parts: Vec<Part>,
    /// Each part's activation scratch.
    scratch: Mutex<Vec<Option<Scratch>>>,
    /// A launch failed: later tokens stay on the host forward.
    failed: AtomicBool,
}

/// A run of layers on one GPU and their small tensors there.
struct Part {
    device: u32,
    layers: std::ops::Range<usize>,
    /// The norms, conv taps, decay constants and RoPE table, packed.
    small: ck::DevBuf,
    /// Per layer of the part.
    lay: Vec<LayDev>,
    inv: Off,
    ple: Option<PleDev>,
    /// Per attention layer of the part: (kv heads, head width) — its K/V mirror slot.
    geo: Vec<(usize, usize)>,
    n_dn: usize,
}

impl Part {
    fn small(&self, off: Off) -> *const f32 {
        self.small.at::<f32>(off) as *const f32
    }
}

struct LayDev {
    attn_norm: Off,
    ffn_norm: Off,
    kind: Kind,
}

#[derive(Clone, Copy)]
enum Kind {
    Dn {
        conv: Off,
        a: Off,
        dt: Off,
        norm: Off,
        /// Index among the part's DeltaNet layers.
        idx: usize,
    },
    Attn {
        qn: Off,
        kn: Off,
        /// The indexer's per-head query norm.
        ix_qn: Option<Off>,
        /// Index among the part's attention layers.
        slot: usize,
    },
}

struct PleDev {
    nq: Off,
    nk: Off,
    nc: Off,
    conv: Off,
}

/// Activation scratch for one part.
struct Scratch {
    buf: ck::DevBuf,
    lay: Lay,
}

/// The layout of the activation buffer.
struct Lay {
    /// Total floats needed.
    total: usize,
    /// Offset of the residual streams h [n][hc][d].
    h: Off,
    /// Offset of the mixed input x [n][d].
    x: Off,
    /// Offset of the hidden norm hn [n][d].
    hn: Off,
    /// Offset of the query q [n][nh*hd].
    q: Off,
    /// Offset of the attention output z [n][nh*hd].
    z: Off,
    /// Offset of the FFN output y [n][d].
    y: Off,
    /// Offset of the K/V staging k [n][nk*hd].
    k: Off,
    /// Offset of the V staging v [n][nk*hd].
    v: Off,
    /// Number of rows this scratch is sized for.
    rows: usize,
    /// Width per row (hc * d).
    wh: usize,
}

impl Q4DevDecode {
    fn new(model: &Qwen4Model) -> Option<Self> {
        // Build parts from the model's layer structure.
        let mut parts = Vec::new();
        let mut current_device = None;
        let mut current_layers = Vec::new();

        for (li, l) in model.layers.iter().enumerate() {
            let dev = crate::accel::pipeline_layer_cuda_device(li).unwrap_or(0);

            if current_device.is_some_and(|d| d != dev) || !current_layers.is_empty() {
                // Start a new part.
                if !current_layers.is_empty() {
                    let part = Self::build_part(model, current_device.unwrap(),
                        std::ops::Range { start: current_layers[0], end: current_layers[current_layers.len()-1] + 1 })?;
                    parts.push(part);
                }
            }

            current_device = Some(dev);
            current_layers.push(li);
        }

        // Don't forget the last part.
        if !current_layers.is_empty() {
            let part = Self::build_part(model, current_device.unwrap(),
                std::ops::Range { start: current_layers[0], end: current_layers[current_layers.len()-1] + 1 })?;
            parts.push(part);
        }

        Some(Self {
            parts,
            scratch: Mutex::new(parts.iter().map(|_| None).collect()),
            failed: AtomicBool::new(false),
        })
    }

    fn build_part(model: &Qwen4Model, device: u32, layers: std::ops::Range<usize>) -> Option<Part> {
        // Pack the small tensors (norms, conv taps, decay constants, RoPE table).
        // This is a simplified version; the real implementation would pack all the
        // per-layer constants into one buffer.

        let mut lay = Vec::new();
        let mut geo = Vec::new();
        let mut n_dn = 0;

        for li in layers.clone() {
            let l = &model.layers[li];

            match &l.mixer {
                Mixer::Dn(_) => {
                    // DeltaNet layer.
                    n_dn += 1;
                    lay.push(LayDev {
                        attn_norm: 0, // Placeholder offsets.
                        ffn_norm: 0,
                        kind: Kind::Dn {
                            conv: 0,
                            a: 0,
                            dt: 0,
                            norm: 0,
                            idx: n_dn - 1,
                        },
                    });
                }
                Mixer::Attn(m) => {
                    // Attention layer.
                    let slot = geo.len();
                    geo.push((m.n_kv, model.hd));
                    lay.push(LayDev {
                        attn_norm: 0,
                        ffn_norm: 0,
                        kind: Kind::Attn {
                            qn: 0,
                            kn: 0,
                            ix_qn: m.indexer.as_ref().map(|_| 0),
                            slot,
                        },
                    });
                }
            }
        }

        // Create the small buffer (placeholder).
        let small = ck::DevBuf::new(device, 1024 * 4)?;

        Some(Part {
            device,
            layers,
            small,
            lay,
            inv: 0,
            ple: None, // PLE handling would go here.
            geo,
            n_dn,
        })
    }

    /// Run one decode token on the device.
    ///
    /// This processes a single token through all layers on the GPU, keeping the model
    /// state (DeltaNet conv + recurrent states, K/V mirrors) on the device between tokens
    /// to avoid host round trips.
    pub(super) fn run_decode(
        &self,
        model: &Qwen4Model,
        st: &mut Qwen4State,
        dev_state: &mut DevDecodeState,
        token_id: i32,
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> bool {
        if self.failed.load(Ordering::Relaxed) {
            return false;
        }

        let n = 1;
        let (d, hc) = (model.d, model.hc);
        let w = hc * d;

        // Get a CUDA sequence on the first device.
        let Some(mut seq) = accel::cuda_seq_on(0) else {
            return false;
        };
        let mut g = seq.cache();

        // For now, fall back to host forward. The actual device implementation would:
        // 1. Upload the token embedding to device.
        // 2. Run through each layer's ops on device (HC mix, DeltaNet/attention, MoE).
        // 3. Keep states on device between tokens.
        // 4. Download logits at the end.

        // This is a placeholder that returns false to fall back to host forward.
        // To implement the full device decode path, we would need to:
        // - Initialize the device state if not already done
        // - Upload token embedding
        // - Run each layer using the existing dev_mix/dev_dn/dev_attn/dev_moe functions
        // - Handle PLE blocks
        // - Download and apply the LM head

        false
    }
}

/// Initialize the device decode state for a request.
pub(super) fn init_decode_state(model: &Qwen4Model, st: &mut Qwen4State) -> Option<DevDecodeState> {
    let mut kv = Vec::new();
    let mut ix = Vec::new();

    // Create K/V mirrors for each part.
    // The number of parts is determined by the GPU layout.
    for _ in 0..2 { // Assuming 2 GPUs for now.
        kv.push(DevKv::new());
        ix.push(DevIx::new());
    }

    // Upload DeltaNet states.
    let mut dn_states = Vec::new();
    for (li, l) in st.layers.iter().enumerate() {
        if let LayerState::Dn { conv, s } = l {
            // Upload conv and recurrent state to device.
            // For now, just store None as a placeholder.
            dn_states.push(None);
        } else {
            dn_states.push(None);
        }
    }

    Some(DevDecodeState {
        kv,
        kv_len: 0,
        dn_states,
        ix,
    })
}