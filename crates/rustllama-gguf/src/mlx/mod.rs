//! A Hugging Face safetensors model directory — an `mlx-community/*` MLX checkpoint
//! (affine-quantized `.weight` / `.scales` / `.biases`, or the `mxfp4` / `nvfp4` /
//! `mxfp8` modes) or an unquantized HF checkpoint — opened as a VIRTUAL GGUF: the
//! `config.json` becomes the metadata the GGUF loaders read, the tensors get their GGUF
//! names and layouts, the tokenizer files ride along. Every loader, peek and inspector
//! that takes a [`Gguf`] reads the directory as it reads a file.
//!
//! The data stays where it can: a tensor kept as stored (f32 / f16 / bf16 with no
//! reorder) is a window of its safetensors file's mapping, as a GGUF tensor is of the
//! GGUF's. Everything else is written once, into the directory's re-lay cache file
//! ([`cache`]: page-cache pages every later open maps) or, without one, into an
//! anonymous mapping:
//! - MLX affine weights re-laid into block formats holding the same codes, scales and
//!   biases ([`relay`]: lossless but for the f16 block headers);
//! - the micro-scaled modes as our MXFP4 / NVFP4 / MXFP8 blocks (lossless);
//! - q / k rows of the interleaved-RoPE families reordered per head (HF stores them
//!   half-split): `gguf_row[h·hd + 2i + j] = hf_row[h·hd + j·hd/2 + i]`;
//! - Gemma 1-3's norms as `1 + w` (f32), fused projections split, HF's per-expert
//!   matrices stacked, the llama3 / LongRoPE frequency divisors as `rope_freqs.weight`.

pub(crate) mod cache;
mod config;
mod names;
pub(crate) mod relay;
pub(crate) mod st;
mod tok;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use memmap2::{Mmap, MmapMut};
use rayon::prelude::*;
use serde_json::Value;

use crate::{GgmlType, Gguf, GgufError, MetadataValue, TensorInfo};

pub use self::cache::{remove_relay_cache, set_relay_cache_dir};

use self::config::Plan;
use self::names::Dest;
use self::relay::{AffineRow, AffineTarget, Header, Micro};
use self::st::{Shards, StDtype, StTensor};

pub(crate) type MlxResult<T> = std::result::Result<T, GgufError>;

pub(crate) fn err(path: &Path, msg: impl Into<String>) -> GgufError {
    GgufError::Import {
        path: path.to_path_buf(),
        msg: msg.into(),
    }
}

pub(crate) fn err_msg(msg: String) -> GgufError {
    GgufError::Import {
        path: PathBuf::new(),
        msg,
    }
}

/// `quant_method`s of other quantizers' safetensors checkpoints (AWQ, GPTQ, ...): their
/// own loader reads those.
const FOREIGN_QUANT: &[&str] = &[
    "awq",
    "gptq",
    "compressed-tensors",
    "bitsandbytes",
    "fp8",
    "hqq",
    "aqlm",
    "eetq",
    "quanto",
    "torchao",
];

fn read_config(dir: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    serde_json::from_str(&text).ok()
}

fn quant_method(root: &Value) -> Option<String> {
    root.get("quantization_config")?
        .get("quant_method")?
        .as_str()
        .map(str::to_ascii_lowercase)
}

/// Whether `dir` is a safetensors model directory this importer opens: a `config.json`
/// naming a `model_type`, at least one `*.safetensors` file, a `tokenizer.json`, and no
/// other quantizer's `quantization_config`.
pub fn is_model_dir(dir: &Path) -> bool {
    if !dir.is_dir() || !dir.join("tokenizer.json").is_file() {
        return false;
    }
    let Some(root) = read_config(dir) else {
        return false;
    };
    if config::model_type(&config::text_config(&root)).is_none() {
        return false;
    }
    if quant_method(&root).is_some_and(|m| FOREIGN_QUANT.contains(&m.as_str())) {
        return false;
    }
    !st::shard_files(dir).is_empty()
}

/// Whether `dir` is an MLX checkpoint: a model directory whose `config.json` carries
/// MLX's `quantization` block.
pub fn is_mlx_dir(dir: &Path) -> bool {
    is_model_dir(dir)
        && read_config(dir).is_some_and(|r| r.get("quantization").is_some_and(|q| q.is_object()))
}

/// The model's own files in `dir` (what deleting the model removes): every
/// `*.safetensors` file, the shard index, the config, tokenizer and template files.
pub fn dir_model_files(dir: &Path) -> Vec<PathBuf> {
    const NAMED: &[&str] = &[
        "model.safetensors.index.json",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "chat_template.json",
    ];
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .filter(|p| {
            p.extension().is_some_and(|x| x == "safetensors")
                || p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| NAMED.contains(&n))
        })
        .collect();
    out.sort();
    out
}

/// Bytes on disk of the directory's weight files.
pub fn dir_weight_bytes(dir: &Path) -> u64 {
    st::shard_files(dir)
        .iter()
        .map(|p| std::fs::metadata(p).map_or(0, |m| m.len()))
        .sum()
}

/// MLX's quantization parameters: the model-wide defaults and per-module overrides
/// (`"model.layers.0.mlp.down_proj": {"group_size": 64, "bits": 6}`, or `false` for a
/// module left unquantized).
struct QuantCfg {
    group: Option<usize>,
    bits: Option<u32>,
    mode: Option<String>,
    overrides: HashMap<String, Option<(usize, u32, Option<String>)>>,
}

impl QuantCfg {
    fn parse(root: &Value) -> Self {
        let q = root
            .get("quantization")
            .or_else(|| root.get("quantization_config"))
            .and_then(|q| q.as_object());
        let mut cfg = QuantCfg {
            group: None,
            bits: None,
            mode: None,
            overrides: HashMap::new(),
        };
        let Some(q) = q else { return cfg };
        let gb = |v: &Value| {
            Some((
                v.get("group_size")?.as_u64()? as usize,
                v.get("bits")?.as_u64()? as u32,
                v.get("mode").and_then(|m| m.as_str()).map(str::to_string),
            ))
        };
        for (k, v) in q {
            match k.as_str() {
                "group_size" => cfg.group = v.as_u64().map(|g| g as usize),
                "bits" => cfg.bits = v.as_u64().map(|b| b as u32),
                "mode" => cfg.mode = v.as_str().map(str::to_string),
                _ if v.is_object() => {
                    cfg.overrides.insert(k.clone(), gb(v));
                }
                _ if v.is_boolean() || v.is_null() => {
                    cfg.overrides.insert(k.clone(), None);
                }
                _ => {}
            }
        }
        cfg
    }

    /// `(group, bits, mode)` the config names for `module`, if any.
    fn for_module(&self, module: &str) -> Option<(usize, u32, Option<String>)> {
        match self.overrides.get(module) {
            Some(Some(o)) => Some(o.clone()),
            Some(None) => None,
            None => Some((self.group?, self.bits?, self.mode.clone())),
        }
    }
}

/// How the rows of a source tensor are read.
#[derive(Clone, Debug)]
enum Src {
    Float(StTensor),
    Affine {
        w: StTensor,
        s: StTensor,
        b: StTensor,
        bits: u32,
        group: usize,
    },
    Micro {
        w: StTensor,
        s: StTensor,
        mode: Micro,
    },
}

impl Src {
    /// The logical shape (elements, row-major).
    fn shape(&self) -> Vec<u64> {
        match self {
            Src::Float(t) => t.shape.clone(),
            Src::Affine { w, s, group, .. } => {
                let mut sh = w.shape.clone();
                *sh.last_mut().unwrap() = s.cols() * *group as u64;
                sh
            }
            Src::Micro { w, s, mode } => {
                let mut sh = w.shape.clone();
                *sh.last_mut().unwrap() = s.cols() * mode.group() as u64;
                sh
            }
        }
    }
}

/// Rows `row0 ..+ rows` of a source (rows = every dimension but the last flattened),
/// optionally reordered within heads of `perm_hd` rows (half-split → interleaved), or by
/// value head (`vperm`: grouped → tiled).
#[derive(Clone, Debug)]
struct Part {
    src: Src,
    row0: u64,
    rows: u64,
    perm_hd: usize,
    vperm: Option<VPerm>,
}

impl Part {
    fn whole(src: Src, rows: u64) -> Self {
        Part {
            src,
            row0: 0,
            rows,
            perm_hd: 0,
            vperm: None,
        }
    }
}

/// HF's Gated DeltaNet keeps value heads GROUPED by key head (value head `j` reads key
/// head `j / r`, `r = n_v / n_k`); the `qwen35` layout TILES them (head `h` reads key head
/// `h % n_k`). Output head `h` is HF head `(h % n_k) * r + h / n_k`: rows (or column
/// blocks) from `start` on, `block` a head.
#[derive(Clone, Copy, Debug)]
struct VPerm {
    start: u64,
    block: u64,
    n_k: u64,
    r: u64,
}

impl VPerm {
    #[inline]
    fn src(&self, i: u64) -> u64 {
        if i < self.start {
            return i;
        }
        let j = i - self.start;
        let (h, w) = (j / self.block, j % self.block);
        let hf = (h % self.n_k) * self.r + h / self.n_k;
        self.start + hf * self.block + w
    }
}

/// Every row's columns moved in blocks of `cols` (one value head each): output block `c`
/// is source block `heads.src(c)`.
#[derive(Clone, Copy, Debug)]
struct ColPerm {
    cols: u64,
    heads: VPerm,
}

#[derive(Clone, Copy, Debug)]
enum Conv {
    /// The float rows as stored.
    Copy,
    /// The float rows as f32.
    F32,
    /// `1 + w` as f32 (Gemma's and HF Qwen3.5's norms).
    PlusOne,
    /// `-exp(w)` as f32: a DeltaNet layer's `A_log` as the decay rate `ssm_a`.
    NegExp,
    Affine(AffineTarget),
    Micro(Micro),
}

enum OutSrc {
    View {
        shard: usize,
        off: usize,
    },
    Rows {
        parts: Vec<Part>,
        conv: Conv,
        k: usize,
        /// Every row's columns reordered in blocks of value heads (`ssm_out`).
        cperm: Option<ColPerm>,
    },
    Data(Vec<u8>),
}

struct Out {
    name: String,
    /// GGUF order (`ne0` first).
    dims: Vec<u64>,
    dtype: GgmlType,
    bytes: u64,
    src: OutSrc,
}

fn float_ggml(t: StDtype) -> GgmlType {
    match t {
        StDtype::F32 => GgmlType::F32,
        StDtype::F16 => GgmlType::F16,
        _ => GgmlType::Bf16,
    }
}

/// The block format an affine weight of `bits` / `group` becomes, and its GGUF type: the
/// MA formats (`crate::ma`, 64-weight blocks) for a group of 64 or a multiple of it — the
/// same codes, the scale / bias as an f16 header, a group of 128 two blocks under one
/// header — and for a group of 32, whose two headers a 64-block cannot hold, Q4_1 / Q5_1
/// (4- / 5-bit: the same codes and headers in 32-weight blocks); any other shape is
/// dequantized to f16.
fn affine_target(bits: u32, group: usize, k: usize) -> (AffineTarget, GgmlType) {
    if group.is_multiple_of(crate::ma::BLOCK) && k.is_multiple_of(crate::ma::BLOCK) {
        if let Some(t) = crate::ma::type_of(bits) {
            return (AffineTarget::Ma(bits), t);
        }
    }
    match bits {
        4 if group.is_multiple_of(32) && k.is_multiple_of(32) => {
            (AffineTarget::Q4_1, GgmlType::Q4_1)
        }
        5 if group.is_multiple_of(32) && k.is_multiple_of(32) => {
            (AffineTarget::Q5_1, GgmlType::Q5_1)
        }
        _ => (AffineTarget::F16, GgmlType::F16),
    }
}

/// The source tensor behind the checkpoint's tensor `name`.
fn source(shards: &Shards, q: &QuantCfg, name: &str) -> MlxResult<Option<Src>> {
    let t = &shards.tensors[name];
    let module = name.strip_suffix(".weight");
    let scales = module.and_then(|m| shards.tensors.get(&format!("{m}.scales")));
    let Some(s) = scales else {
        if t.dtype.is_float() {
            return Ok(Some(Src::Float(t.clone())));
        }
        // Integer buffers (position ids, ...) are not weights.
        return Ok(None);
    };
    let module = module.unwrap();
    let biases = shards.tensors.get(&format!("{module}.biases"));
    let bad = |m: String| err_msg(format!("{name}: {m}"));
    let wcols = t.cols();
    let scols = s.cols();
    if t.rows() != s.rows() || scols == 0 {
        return Err(bad("scales do not match the packed weight's rows".into()));
    }
    let (cfg_group, cfg_bits, cfg_mode) = match q.for_module(module) {
        Some((g, b, m)) => (Some(g), Some(b), m),
        None => (None, None, None),
    };
    // The words a row holds pin bits * K; the scales pin K / group. Take the config's
    // values where they agree with the shapes, else the one consistent reading.
    let fits = |g: usize, b: u32| wcols * 32 == scols * g as u64 * b as u64;
    match biases {
        Some(b) => {
            let (group, bits) = match (cfg_group, cfg_bits) {
                (Some(g), Some(bt)) if fits(g, bt) => (g, bt),
                _ => [64usize, 32, 128]
                    .iter()
                    .flat_map(|&g| [4u32, 8, 2, 3, 5, 6].map(|bt| (g, bt)))
                    .find(|&(g, bt)| fits(g, bt))
                    .ok_or_else(|| bad("cannot infer group size / bits from the shapes".into()))?,
            };
            if !s.dtype.is_float() || s.dtype != b.dtype || b.shape != s.shape {
                return Err(bad("scales / biases of unexpected dtype or shape".into()));
            }
            Ok(Some(Src::Affine {
                w: t.clone(),
                s: s.clone(),
                b: b.clone(),
                bits,
                group,
            }))
        }
        None => {
            let mode = match cfg_mode.as_deref() {
                Some("mxfp4") => Micro::Mxfp4,
                Some("nvfp4") => Micro::Nvfp4,
                Some("mxfp8") => Micro::Mxfp8,
                _ if fits(16, 4) => Micro::Nvfp4,
                _ if fits(32, 4) => Micro::Mxfp4,
                _ if fits(32, 8) => Micro::Mxfp8,
                _ => return Err(bad("scales without biases of an unknown mode".into())),
            };
            if !fits(mode.group(), mode.bits() as u32) || s.dtype != StDtype::U8 {
                return Err(bad(format!("not a {mode:?} weight")));
            }
            Ok(Some(Src::Micro {
                w: t.clone(),
                s: s.clone(),
                mode,
            }))
        }
    }
}

/// A float source kept as stored is a window of its file's mapping, where the window is
/// aligned for its element type.
fn view_of(t: &StTensor, row0: u64, rows: u64) -> Option<(usize, usize, usize)> {
    let row_bytes = t.cols() as usize * t.dtype.size();
    let off = t.off + row0 as usize * row_bytes;
    let len = rows as usize * row_bytes;
    // A view needs its element alignment (the loaders cast f32 data in place). Many
    // mlx-community files leave the header unpadded: their data starts at an odd byte.
    off.is_multiple_of(t.dtype.size())
        .then_some((t.shard, off, len))
}

/// Lay out one GGUF tensor from its parts. `small` marks a tensor the GGUF layout keeps
/// in f32 whatever the checkpoint's float type (norms, biases, a DeltaNet layer's conv
/// taps and decay parameters).
fn out_tensor(
    p: &Plan,
    name: String,
    parts: Vec<Part>,
    shape: Vec<u64>,
    allow_view: bool,
    small: bool,
    cperm: Option<ColPerm>,
) -> MlxResult<Out> {
    let src = &parts[0].src;
    let k = *shape.last().unwrap() as usize;
    let rows: u64 = parts.iter().map(|x| x.rows).sum();
    let dims: Vec<u64> = shape.iter().rev().copied().collect();
    let permuted = parts.iter().any(|x| x.perm_hd > 0 || x.vperm.is_some()) || cperm.is_some();
    let plus_one = names::plus_one(p, &name);
    let (dtype, conv) = match src {
        Src::Float(_) if names::is_ssm_a(&name) => (GgmlType::F32, Conv::NegExp),
        Src::Float(_) if plus_one => (GgmlType::F32, Conv::PlusOne),
        Src::Float(t) if small && t.dtype != StDtype::F32 => (GgmlType::F32, Conv::F32),
        Src::Float(t) => {
            if allow_view
                && parts.len() == 1
                && !permuted
                && matches!(t.dtype, StDtype::F32 | StDtype::F16 | StDtype::BF16)
            {
                if let Some((shard, off, len)) = view_of(t, parts[0].row0, parts[0].rows) {
                    return Ok(Out {
                        name,
                        dims,
                        dtype: float_ggml(t.dtype),
                        bytes: len as u64,
                        src: OutSrc::View { shard, off },
                    });
                }
            }
            match t.dtype {
                StDtype::F32 | StDtype::F16 | StDtype::BF16 => (float_ggml(t.dtype), Conv::Copy),
                _ => (GgmlType::F32, Conv::F32),
            }
        }
        Src::Affine { bits, group, .. } => {
            let (t, g) = affine_target(*bits, *group, k);
            (g, Conv::Affine(t))
        }
        Src::Micro { mode, .. } => (
            match mode {
                Micro::Mxfp4 => GgmlType::Mxfp4,
                Micro::Nvfp4 => GgmlType::Nvfp4,
                Micro::Mxfp8 => GgmlType::Mxfp8,
            },
            Conv::Micro(*mode),
        ),
    };
    if let Some(c) = cperm {
        // Whole value heads move: a head must hold whole quantization groups (and whole
        // bytes of codes).
        let (bits, group) = match src {
            Src::Float(t) => (8 * t.dtype.size(), 1),
            Src::Affine { bits, group, .. } => (*bits as usize, *group),
            Src::Micro { mode, .. } => (mode.bits(), mode.group()),
        };
        let b = c.cols as usize;
        if !b.is_multiple_of(group) || !(b * bits).is_multiple_of(8) || !k.is_multiple_of(b) {
            return Err(err_msg(format!(
                "{name}: value heads of {b} columns do not hold whole groups of {group}"
            )));
        }
    }
    let row_bytes = out_row_bytes(conv, src, k);
    Ok(Out {
        name,
        dims,
        dtype,
        bytes: rows * row_bytes as u64,
        src: OutSrc::Rows {
            parts,
            conv,
            k,
            cperm,
        },
    })
}

fn out_row_bytes(conv: Conv, src: &Src, k: usize) -> usize {
    match conv {
        Conv::Copy => match src {
            Src::Float(t) => k * t.dtype.size(),
            _ => unreachable!(),
        },
        Conv::F32 | Conv::PlusOne | Conv::NegExp => 4 * k,
        Conv::Affine(t) => t.row_bytes(k),
        Conv::Micro(m) => m.row_bytes(k),
    }
}

/// The source row behind output row `i` of a part (`perm_hd`: half-split → interleaved;
/// `vperm`: grouped value heads → tiled).
#[inline]
fn src_row(part: &Part, i: u64) -> u64 {
    if let Some(v) = &part.vperm {
        return part.row0 + v.src(i);
    }
    if part.perm_hd == 0 {
        return part.row0 + i;
    }
    let hd = part.perm_hd as u64;
    let (h, w) = (i / hd, i % hd);
    part.row0 + h * hd + (w % 2) * (hd / 2) + w / 2
}

/// One source row: the float elements, or the packed codes with the row's scales (and
/// biases), each as stored.
struct RowIn<'a> {
    w: std::borrow::Cow<'a, [u8]>,
    s: std::borrow::Cow<'a, [u8]>,
    b: std::borrow::Cow<'a, [u8]>,
}

/// Row `r` of `src`, `k` logical columns wide.
fn row_in<'a>(shards: &'a Shards, src: &Src, k: usize, r: u64) -> RowIn<'a> {
    let r = r as usize;
    let cut = |bytes: &'a [u8], n: usize| std::borrow::Cow::Borrowed(&bytes[r * n..(r + 1) * n]);
    let none = std::borrow::Cow::Borrowed(&[][..]);
    match src {
        Src::Float(t) => RowIn {
            w: cut(shards.bytes(t), k * t.dtype.size()),
            s: none.clone(),
            b: none,
        },
        Src::Affine {
            w,
            s,
            b,
            bits,
            group,
        } => {
            let ng = k / group;
            RowIn {
                w: cut(shards.bytes(w), k * *bits as usize / 8),
                s: cut(shards.bytes(s), ng * s.dtype.size()),
                b: cut(shards.bytes(b), ng * b.dtype.size()),
            }
        }
        Src::Micro { w, s, mode } => RowIn {
            w: cut(shards.bytes(w), k * mode.bits() / 8),
            s: cut(shards.bytes(s), k / mode.group()),
            b: none,
        },
    }
}

/// `row` with its columns moved in whole value heads: output block `c` is source block
/// `cp.heads.src(c)` (a block of `cp.cols` columns).
fn permute_cols(src: &Src, k: usize, row: RowIn, cp: &ColPerm) -> RowIn<'static> {
    let blocks = k / cp.cols as usize;
    // Bytes of one block in each of the row's arrays.
    let (wb, sb, bb) = match src {
        Src::Float(t) => (cp.cols as usize * t.dtype.size(), 0, 0),
        Src::Affine {
            s, b, bits, group, ..
        } => {
            let g = cp.cols as usize / group;
            (
                cp.cols as usize * *bits as usize / 8,
                g * s.dtype.size(),
                g * b.dtype.size(),
            )
        }
        Src::Micro { mode, .. } => (
            cp.cols as usize * mode.bits() / 8,
            cp.cols as usize / mode.group(),
            0,
        ),
    };
    let take = |a: &[u8], n: usize| -> Vec<u8> {
        if n == 0 {
            return Vec::new();
        }
        (0..blocks as u64)
            .flat_map(|c| {
                let s = cp.heads.src(c) as usize;
                a[s * n..(s + 1) * n].iter().copied()
            })
            .collect()
    };
    RowIn {
        w: take(&row.w, wb).into(),
        s: take(&row.s, sb).into(),
        b: take(&row.b, bb).into(),
    }
}

/// Write one output row from a source row.
fn write_row(src: &Src, conv: Conv, k: usize, row: &RowIn, out: &mut [u8], inexact: &AtomicU64) {
    match (src, conv) {
        (Src::Float(_), Conv::Copy) => out.copy_from_slice(&row.w),
        (Src::Float(t), Conv::F32 | Conv::PlusOne | Conv::NegExp) => {
            let h = Header {
                bytes: &row.w,
                dtype: t.dtype,
            };
            for (i, o) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let v = match conv {
                    Conv::PlusOne => h.get(i) + 1.0,
                    Conv::NegExp => -h.get(i).exp(),
                    _ => h.get(i),
                };
                o.copy_from_slice(&v.to_le_bytes());
            }
        }
        (
            Src::Affine {
                s, b, bits, group, ..
            },
            Conv::Affine(target),
        ) => {
            let row = AffineRow {
                codes: &row.w,
                scales: Header {
                    bytes: &row.s,
                    dtype: s.dtype,
                },
                biases: Header {
                    bytes: &row.b,
                    dtype: b.dtype,
                },
                g0: 0,
                k,
                bits: *bits,
                group: *group,
            };
            let n = relay::relay_affine_row(target, &row, out);
            if n > 0 {
                inexact.fetch_add(n, Ordering::Relaxed);
            }
        }
        (Src::Micro { mode, .. }, Conv::Micro(_)) => {
            relay::relay_micro_row(*mode, &row.w, &row.s, out)
        }
        _ => unreachable!("conversion {conv:?} of {src:?}"),
    }
}

/// Fill one built tensor's bytes.
fn fill(shards: &Shards, out: &Out, dst: &mut [u8], inexact: &AtomicU64) {
    match &out.src {
        OutSrc::View { .. } => {}
        OutSrc::Data(d) => dst.copy_from_slice(d),
        OutSrc::Rows {
            parts,
            conv,
            k,
            cperm,
        } => {
            let rb = out_row_bytes(*conv, &parts[0].src, *k);
            let mut rest = dst;
            for part in parts {
                let (mine, tail) = std::mem::take(&mut rest).split_at_mut(part.rows as usize * rb);
                rest = tail;
                mine.par_chunks_exact_mut(rb)
                    .enumerate()
                    .with_min_len(64)
                    .for_each(|(i, row)| {
                        let r = row_in(shards, &part.src, *k, src_row(part, i as u64));
                        let r = match cperm {
                            Some(cp) => permute_cols(&part.src, *k, r, cp),
                            None => r,
                        };
                        write_row(&part.src, *conv, *k, &r, row, inexact)
                    });
            }
        }
    }
}

/// The source rows a part's output rows `r0 .. r1` read, as one span `[lo, hi)`.
fn src_span(part: &Part, r0: u64, r1: u64) -> (u64, u64) {
    if part.perm_hd == 0 && part.vperm.is_none() {
        return (part.row0 + r0, part.row0 + r1);
    }
    (r0..r1).fold((u64::MAX, 0), |(lo, hi), i| {
        let s = src_row(part, i);
        (lo.min(s), hi.max(s + 1))
    })
}

/// Drop source rows `lo .. hi` of `src` (every array behind them) from the working set:
/// read once by the re-lay, they are not read again ([`cache::release`]).
fn release_src(shards: &Shards, src: &Src, k: usize, lo: u64, hi: u64) {
    if hi <= lo {
        return;
    }
    let rel = |t: &StTensor, row_bytes: usize| {
        let off = t.off + lo as usize * row_bytes;
        let len = ((hi - lo) as usize * row_bytes).min((t.off + t.len).saturating_sub(off));
        cache::release(&shards.maps[t.shard], off, len);
    };
    match src {
        Src::Float(t) => rel(t, k * t.dtype.size()),
        Src::Affine {
            w,
            s,
            b,
            bits,
            group,
        } => {
            let ng = k / group;
            rel(w, k * *bits as usize / 8);
            rel(s, ng * s.dtype.size());
            rel(b, ng * b.dtype.size());
        }
        Src::Micro { w, s, mode } => {
            rel(w, k * mode.bits() / 8);
            rel(s, k / mode.group());
        }
    }
}

/// Output bytes a re-lay job writes at once into the cache file (a job's rows are
/// written from one buffer, then their source pages released).
const JOB_BYTES: usize = 1 << 20;

/// Order source names as a GGUF lists its tensors: the embedding, the layers in order,
/// then the rest.
fn sort_key(name: &str) -> (usize, String) {
    let layer = name
        .strip_prefix("model.layers.")
        .and_then(|r| r.split_once('.'))
        .and_then(|(i, _)| i.parse::<usize>().ok());
    match layer {
        Some(l) => (l + 1, name.to_string()),
        None if name.contains("embed_tokens") => (0, name.to_string()),
        None => (usize::MAX, name.to_string()),
    }
}

/// Open `dir` as a virtual GGUF.
pub(crate) fn open_dir(dir: &Path) -> MlxResult<Gguf> {
    open_dir_in(dir, cache::root())
}

/// Open `dir` as a virtual GGUF, its re-lay cache under `cache_root` (none: re-laid into
/// memory).
pub(crate) fn open_dir_in(dir: &Path, cache_root: Option<PathBuf>) -> MlxResult<Gguf> {
    let t0 = std::time::Instant::now();
    let root = read_config(dir).ok_or_else(|| err(dir, "no readable config.json"))?;
    if let Some(m) = quant_method(&root).filter(|m| FOREIGN_QUANT.contains(&m.as_str())) {
        return Err(err(
            dir,
            format!("{m}-quantized checkpoints are not read by this importer"),
        ));
    }
    let cfg = config::text_config(&root);
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model")
        .to_string();
    let mut plan = config::plan(&cfg, &name).map_err(|e| with_path(e, dir))?;
    let quant = QuantCfg::parse(&root);
    let shards = st::open(dir)?;
    if plan.hybrid.is_some() {
        // HF's Qwen3.5 / Qwen3-Next checkpoints store their RMSNorms as offsets from 1 and
        // the conv taps channels-first ([C, 1, K]); an MLX conversion holds `1 + w` and
        // [C, K, 1] (mlx-lm's sanitize does both). The conv layout tells them apart.
        plan.norm_plus_one = shards
            .tensors
            .iter()
            .any(|(n, t)| n.ends_with("conv1d.weight") && t.shape.last().is_some_and(|&d| d != 1));
    }

    // Every tensor's GGUF destination.
    let mut names: Vec<(String, String)> = shards
        .tensors
        .keys()
        .filter(|n| !n.ends_with(".scales") && !n.ends_with(".biases"))
        .filter_map(|n| names::canonical(n).map(|c| (c, n.clone())))
        .collect();
    names.sort_by_key(|(c, _)| sort_key(c));

    let mut outs: Vec<Out> = Vec::new();
    let mut experts: BTreeMap<String, Vec<(usize, Src)>> = BTreeMap::new();
    let mut skipped: Vec<String> = Vec::new();
    for (canon, orig) in &names {
        let Some(dest) = names::map(&plan, canon) else {
            skipped.push(orig.clone());
            continue;
        };
        let Some(src) = source(&shards, &quant, orig).map_err(|e| with_path(e, dir))? else {
            skipped.push(orig.clone());
            continue;
        };
        let mut shape = src.shape();
        let small = shape.len() == 1;
        match dest {
            Dest::One(gname) => {
                let conv_taps = gname.ends_with(".ssm_conv1d.weight");
                if conv_taps {
                    // [channels, K, 1] (MLX) or [channels, 1, K] (HF): the same bytes,
                    // the GGUF's [channels][K].
                    shape.retain(|&d| d != 1);
                }
                let k = *shape.last().unwrap_or(&1);
                let rows: u64 = shape[..shape.len().saturating_sub(1)].iter().product();
                let perm = if plan.interleave_qk {
                    names::qk_head_rows(&plan, &gname).unwrap_or(0)
                } else {
                    0
                };
                let vperm = names::v_head_rows(&plan, &gname).map(|(start, block)| {
                    let h = plan.hybrid.unwrap();
                    VPerm {
                        start,
                        block,
                        n_k: h.n_k as u64,
                        r: (h.n_v / h.n_k) as u64,
                    }
                });
                let cperm = names::v_head_cols(&plan, &gname).map(|cols| {
                    let h = plan.hybrid.unwrap();
                    ColPerm {
                        cols,
                        heads: VPerm {
                            start: 0,
                            block: 1,
                            n_k: h.n_k as u64,
                            r: (h.n_v / h.n_k) as u64,
                        },
                    }
                });
                // A permuted vector (bias, head norm, per-head decay) reorders single
                // elements: one element a row.
                let (rows_u, shape_u) = if (perm > 0 || vperm.is_some()) && shape.len() == 1 {
                    (k, vec![k, 1])
                } else {
                    (rows, shape.clone())
                };
                let part = Part {
                    vperm,
                    perm_hd: perm,
                    ..Part::whole(src, rows_u)
                };
                let mut o = out_tensor(
                    &plan,
                    gname,
                    vec![part],
                    shape_u,
                    true,
                    small || conv_taps,
                    cperm,
                )?;
                if shape.len() == 1 {
                    o.dims = vec![k];
                }
                outs.push(o);
            }
            Dest::Split(list) => {
                let k = *shape.last().unwrap_or(&1);
                let rows: u64 = shape[..shape.len().saturating_sub(1)].iter().product();
                let total: u64 = list.iter().map(|(_, n)| n).sum();
                if total != rows {
                    return Err(err(
                        dir,
                        format!("{orig}: {rows} rows, the split expects {total}"),
                    ));
                }
                let mut row0 = 0;
                for (gname, n) in list {
                    let perm = if plan.interleave_qk {
                        names::qk_head_rows(&plan, &gname).unwrap_or(0)
                    } else {
                        0
                    };
                    let part = Part {
                        row0,
                        perm_hd: perm,
                        ..Part::whole(src.clone(), n)
                    };
                    outs.push(out_tensor(
                        &plan,
                        gname,
                        vec![part],
                        vec![n, k],
                        true,
                        false,
                        None,
                    )?);
                    row0 += n;
                }
            }
            Dest::Expert { name, expert } => experts.entry(name).or_default().push((expert, src)),
        }
    }
    // HF's per-expert matrices, stacked in expert order.
    for (gname, mut list) in experts {
        list.sort_by_key(|(e, _)| *e);
        if list.iter().enumerate().any(|(i, (e, _))| i != *e) {
            return Err(err(
                dir,
                format!("{gname}: the experts are not 0..{}", list.len()),
            ));
        }
        let shape = list[0].1.shape();
        if list.iter().any(|(_, s)| s.shape() != shape) {
            return Err(err(dir, format!("{gname}: experts of different shapes")));
        }
        let rows: u64 = shape[..shape.len() - 1].iter().product();
        let n = list.len() as u64;
        let parts = list
            .into_iter()
            .map(|(_, src)| Part::whole(src, rows))
            .collect();
        let mut full = vec![n];
        full.extend_from_slice(&shape);
        outs.push(out_tensor(&plan, gname, parts, full, false, false, None)?);
    }
    if let Some(f) = &plan.rope_freqs {
        outs.push(Out {
            name: "rope_freqs.weight".into(),
            dims: vec![f.len() as u64],
            dtype: GgmlType::F32,
            bytes: f.len() as u64 * 4,
            src: OutSrc::Data(f.iter().flat_map(|v| v.to_le_bytes()).collect()),
        });
    }
    {
        let mut seen = std::collections::HashSet::new();
        for o in &outs {
            if !seen.insert(o.name.as_str()) {
                return Err(err(dir, format!("two tensors map to {}", o.name)));
            }
        }
    }
    if !outs.iter().any(|o| o.name == "token_embd.weight") {
        return Err(err(dir, "no embedding (model.embed_tokens.weight)"));
    }

    // The re-laid data: every built tensor, 64-byte aligned, from `cache::DATA_START` of
    // the cache file (or of the anonymous mapping, laid out the same).
    let mut total = 0u64;
    let mut at: Vec<Option<u64>> = Vec::with_capacity(outs.len());
    for o in &outs {
        if matches!(o.src, OutSrc::View { .. }) {
            at.push(None);
        } else {
            total = total.div_ceil(64) * 64;
            at.push(Some(total));
            total += o.bytes;
        }
    }
    let anon_shard = shards.maps.len();

    // The cache file, its key (the weight files, config.json, the importer, and this
    // table), and its data if a valid one is there.
    let cache_target = cache_root.filter(|_| total > 0).map(|root| {
        let mut h = cache::key_base(dir, &shards.paths);
        for (o, a) in outs.iter().zip(&at) {
            if let Some(a) = a {
                h.str(&o.name);
                h.str(&format!("{:?}", o.dtype));
                for &d in &o.dims {
                    h.u64(d);
                }
                h.u64(*a);
                h.u64(o.bytes);
            }
        }
        (cache::file_for(&root, dir), h.0)
    });
    let cached = cache_target
        .as_ref()
        .and_then(|(path, key)| cache::open_valid(path, *key, total));

    let mut metadata = plan.meta.clone();
    metadata.extend(tok::metadata(dir, &root, plan.vocab_size)?);
    metadata.push((
        "general.alignment".into(),
        MetadataValue::U32(crate::GGUF_DEFAULT_ALIGNMENT as u32),
    ));

    let tensors: Vec<TensorInfo> = outs
        .iter()
        .zip(&at)
        .map(|(o, a)| {
            let (shard, abs) = match (&o.src, a) {
                (OutSrc::View { shard, off }, _) => (*shard, *off as u64),
                (_, Some(a)) => (anon_shard, cache::DATA_START + *a),
                _ => unreachable!(),
            };
            TensorInfo {
                name: o.name.clone(),
                dims: o.dims.clone(),
                dtype: o.dtype,
                rel_offset: abs,
                abs_offset: abs,
                byte_size: o.bytes,
                shard,
            }
        })
        .collect();

    let views = outs
        .iter()
        .filter(|o| matches!(o.src, OutSrc::View { .. }))
        .count();
    let relay = match (&cached, &cache_target) {
        _ if total == 0 => "none",
        (Some(_), _) => "cache file",
        (None, Some(_)) => "on first use, into the cache file",
        (None, None) => "on first use, into memory",
    };
    tracing::debug!(
        dir = %dir.display(),
        arch = %plan.arch,
        tensors = tensors.len(),
        views,
        relaid_mib = total / (1 << 20),
        relay,
        ms = t0.elapsed().as_millis() as u64,
        "opened safetensors model directory as GGUF"
    );
    if !skipped.is_empty() {
        tracing::debug!(count = skipped.len(), first = %skipped[0], "tensors not read");
    }

    let mut mmaps = shards.maps.clone();
    let paths = shards.paths.clone();
    if let Some(m) = cached {
        // The re-laid tensors are the cache file's: shard `shards.maps.len()`, as the
        // built mapping would be. Nothing is re-laid and no source data is read.
        mmaps.push(Arc::new(m));
        return Ok(Gguf::from_virtual(
            dir.to_path_buf(),
            mmaps,
            paths,
            metadata,
            tensors,
            None,
        ));
    }
    let built: Vec<(Out, u64)> = outs
        .into_iter()
        .zip(at)
        .filter_map(|(o, a)| a.map(|a| (o, a)))
        .collect();
    let built = (total > 0).then(|| {
        Arc::new(Built {
            dir: dir.to_path_buf(),
            shards,
            outs: built,
            total,
            cache: cache_target,
            map: OnceLock::new(),
        })
    });
    Ok(Gguf::from_virtual(
        dir.to_path_buf(),
        mmaps,
        paths,
        metadata,
        tensors,
        built,
    ))
}

/// The written half of a virtual GGUF: every tensor not read in place, re-laid on first
/// access to its data — into the directory's cache file where there is a cache area
/// (then mapped, as every later open maps it), else into one anonymous mapping. A
/// metadata peek (and most opens are peeks: the context window, the architecture, the
/// tokenizer) reads only the headers. Either way the data starts at
/// [`cache::DATA_START`].
pub(crate) struct Built {
    dir: PathBuf,
    shards: Shards,
    outs: Vec<(Out, u64)>,
    total: u64,
    /// The cache file to write, and its key.
    cache: Option<(PathBuf, u128)>,
    map: OnceLock<Arc<Mmap>>,
}

impl Built {
    /// Bytes of the re-laid data.
    pub(crate) fn len(&self) -> u64 {
        self.total
    }

    /// The mapping, written on first use. Panics only where the anonymous mapping
    /// cannot be had (out of address space / memory): every source was checked at open.
    pub(crate) fn map(&self) -> &Arc<Mmap> {
        self.map.get_or_init(|| {
            let t0 = std::time::Instant::now();
            let inexact = AtomicU64::new(0);
            let mut how = "memory";
            let mut m = self.cache.as_ref().and_then(|(path, key)| {
                // Another opener may have written it since this one opened.
                if let Some(m) = cache::open_valid(path, *key, self.total) {
                    how = "cache file (another opener's)";
                    return Some(m);
                }
                match cache::write(path, *key, self.total, &self.dir, |f| {
                    self.fill_file(f, &inexact)
                }) {
                    Ok(m) => {
                        how = "cache file";
                        Some(m)
                    }
                    Err(e) => {
                        tracing::warn!(
                            dir = %self.dir.display(),
                            cache = %path.display(),
                            error = %e,
                            "could not write the re-lay cache: re-laying into memory"
                        );
                        inexact.store(0, Ordering::Relaxed);
                        None
                    }
                }
            });
            if m.is_none() {
                m = Some(self.fill_anon(&inexact));
            }
            let m = Arc::new(m.unwrap());
            crate::note_live_mapping(&m);
            let n_inexact = inexact.load(Ordering::Relaxed);
            tracing::info!(
                dir = %self.dir.display(),
                tensors = self.outs.len(),
                mib = self.total / (1 << 20),
                ms = t0.elapsed().as_millis() as u64,
                into = how,
                "wrote the re-laid tensors of a safetensors model directory"
            );
            if n_inexact > 0 {
                tracing::warn!(
                    count = n_inexact,
                    "quantization scales / biases rounded on the way to f16 block headers"
                );
            }
            m
        })
    }

    /// Re-lay into the cache file `f`: jobs of up to [`JOB_BYTES`] of output rows across
    /// the pool, each written with one positioned write — the pages go to the page
    /// cache, never the working set — and its source pages released once read.
    fn fill_file(&self, f: &std::fs::File, inexact: &AtomicU64) -> std::io::Result<()> {
        enum Job<'a> {
            Data(&'a [u8], u64),
            Rows {
                part: &'a Part,
                conv: Conv,
                k: usize,
                cperm: Option<ColPerm>,
                rb: usize,
                /// File offset of row `r0`.
                at: u64,
                r0: u64,
                r1: u64,
            },
        }
        let mut jobs = Vec::new();
        for (o, a) in &self.outs {
            let at = cache::DATA_START + a;
            match &o.src {
                OutSrc::View { .. } => {}
                OutSrc::Data(d) => jobs.push(Job::Data(d, at)),
                OutSrc::Rows {
                    parts,
                    conv,
                    k,
                    cperm,
                } => {
                    let rb = out_row_bytes(*conv, &parts[0].src, *k);
                    let step = (JOB_BYTES / rb.max(1)).max(1) as u64;
                    let mut base = at;
                    for part in parts {
                        let mut r0 = 0;
                        while r0 < part.rows {
                            let r1 = (r0 + step).min(part.rows);
                            jobs.push(Job::Rows {
                                part,
                                conv: *conv,
                                k: *k,
                                cperm: *cperm,
                                rb,
                                at: base + r0 * rb as u64,
                                r0,
                                r1,
                            });
                            r0 = r1;
                        }
                        base += part.rows * rb as u64;
                    }
                }
            }
        }
        jobs.into_par_iter()
            .try_for_each_init(Vec::new, |buf: &mut Vec<u8>, job| match job {
                Job::Data(d, at) => cache::write_all_at(f, d, at),
                Job::Rows {
                    part,
                    conv,
                    k,
                    cperm,
                    rb,
                    at,
                    r0,
                    r1,
                } => {
                    let n = (r1 - r0) as usize * rb;
                    if buf.len() < n {
                        buf.resize(n, 0);
                    }
                    // Every writer fills its whole row: no stale bytes from an earlier job.
                    for (j, row) in buf[..n].chunks_exact_mut(rb).enumerate() {
                        let r = row_in(&self.shards, &part.src, k, src_row(part, r0 + j as u64));
                        let r = match &cperm {
                            Some(cp) => permute_cols(&part.src, k, r, cp),
                            None => r,
                        };
                        write_row(&part.src, conv, k, &r, row, inexact);
                    }
                    cache::write_all_at(f, &buf[..n], at)?;
                    let (lo, hi) = src_span(part, r0, r1);
                    release_src(&self.shards, &part.src, k, lo, hi);
                    Ok(())
                }
            })
    }

    /// Re-lay into an anonymous mapping (no cache area, or the cache file could not be
    /// written), then release the source pages read.
    fn fill_anon(&self, inexact: &AtomicU64) -> Mmap {
        let len = (cache::DATA_START + self.total) as usize;
        let mut m = MmapMut::map_anon(len)
            .unwrap_or_else(|e| panic!("{}: map {len} bytes: {e}", self.dir.display()));
        // 2 MiB pages before a byte is written (THP in `madvise` mode, Ubuntu's default,
        // gives an unadvised mapping 4 KiB pages, faulted in interleaved across the rayon
        // fill's threads — the slow layout, see rustllama_tensor::huge). 10-core Broadwell,
        // Qwen3-0.6B-8bit (MA8) decode at depth 512: 30.5-31.0 -> 40.6-40.9 tok/s (its
        // Q8_0 GGUF, mapped, 34.1-34.7; llama.cpp CPU 36.9). `RUSTLLAMA_HUGE_PAGES=0`.
        #[cfg(target_os = "linux")]
        if std::env::var("RUSTLLAMA_HUGE_PAGES").map_or(true, |v| v != "0") {
            let _ = m.advise(memmap2::Advice::HugePage);
        }
        {
            let mut jobs: Vec<(&Out, &mut [u8])> = Vec::with_capacity(self.outs.len());
            let mut rest: &mut [u8] = &mut m[cache::DATA_START as usize..];
            let mut pos = 0u64;
            for (o, a) in &self.outs {
                let (_, tail) = std::mem::take(&mut rest).split_at_mut((a - pos) as usize);
                let (mine, tail) = tail.split_at_mut(o.bytes as usize);
                jobs.push((o, mine));
                rest = tail;
                pos = a + o.bytes;
            }
            jobs.into_par_iter()
                .for_each(|(o, dst)| fill(&self.shards, o, dst, inexact));
        }
        for (o, _) in &self.outs {
            if let OutSrc::Rows { parts, k, .. } = &o.src {
                for part in parts {
                    let (lo, hi) = src_span(part, 0, part.rows);
                    release_src(&self.shards, &part.src, *k, lo, hi);
                }
            }
        }
        m.make_read_only()
            .unwrap_or_else(|e| panic!("{}: protect: {e}", self.dir.display()))
    }
}

fn with_path(e: GgufError, dir: &Path) -> GgufError {
    match e {
        GgufError::Import { path, msg } if path.as_os_str().is_empty() => GgufError::Import {
            path: dir.to_path_buf(),
            msg,
        },
        e => e,
    }
}

#[cfg(test)]
mod tests;
