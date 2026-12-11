//! The safetensors files of a model directory: mapped, headers parsed.
//!
//! A safetensors file is a u64 little-endian header length, a JSON header (`{name:
//! {dtype, shape, data_offsets: [begin, end]}, "__metadata__": {..}}`), then the data;
//! `data_offsets` are relative to the end of the header.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::{Mmap, MmapOptions};

use super::{err, MlxResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StDtype {
    F64,
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
    F8E4M3,
    F8E5M2,
}

impl StDtype {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "F64" => Self::F64,
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "I16" => Self::I16,
            "I8" => Self::I8,
            "U64" => Self::U64,
            "U32" => Self::U32,
            "U16" => Self::U16,
            "U8" => Self::U8,
            "BOOL" => Self::Bool,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E5M2" => Self::F8E5M2,
            _ => return None,
        })
    }

    pub(crate) fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool | Self::F8E4M3 | Self::F8E5M2 => 1,
        }
    }

    pub(crate) fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }
}

/// One tensor of a shard, located in its mapping.
#[derive(Debug, Clone)]
pub(crate) struct StTensor {
    pub dtype: StDtype,
    /// Row-major (HF / PyTorch) shape.
    pub shape: Vec<u64>,
    pub shard: usize,
    /// Byte offset of the data in the shard's mapping.
    pub off: usize,
    pub len: usize,
}

impl StTensor {
    /// Elements of the last dimension (a row).
    pub(crate) fn cols(&self) -> u64 {
        self.shape.last().copied().unwrap_or(1)
    }
    /// Rows: the product of every dimension but the last.
    pub(crate) fn rows(&self) -> u64 {
        let n = self.shape.len();
        if n == 0 {
            1
        } else {
            self.shape[..n - 1].iter().product()
        }
    }
}

pub(crate) struct Shards {
    pub paths: Vec<PathBuf>,
    pub maps: Vec<Arc<Mmap>>,
    pub tensors: HashMap<String, StTensor>,
}

impl Shards {
    pub(crate) fn bytes(&self, t: &StTensor) -> &[u8] {
        &self.maps[t.shard][t.off..t.off + t.len]
    }
}

/// The weight files of `dir`, in order: the files the index names
/// (`model.safetensors.index.json`'s `weight_map`), else every `*.safetensors`.
pub(crate) fn shard_files(dir: &Path) -> Vec<PathBuf> {
    let index = dir.join("model.safetensors.index.json");
    if let Ok(text) = std::fs::read_to_string(&index) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(map) = v.get("weight_map").and_then(|m| m.as_object()) {
                let mut files: Vec<String> = map
                    .values()
                    .filter_map(|f| f.as_str().map(str::to_string))
                    .collect();
                files.sort();
                files.dedup();
                let paths: Vec<PathBuf> = files.iter().map(|f| dir.join(f)).collect();
                if !paths.is_empty() && paths.iter().all(|p| p.is_file()) {
                    return paths;
                }
            }
        }
    }
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors") && p.is_file())
        .collect();
    paths.sort();
    // Mistral's repos ship the same weights twice (`consolidated.safetensors` in its own
    // naming beside the HF shards): take the HF ones.
    if paths.len() > 1 {
        paths.retain(|p| {
            !p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("consolidated"))
        });
    }
    paths
}

/// Map every shard and index its tensors.
pub(crate) fn open(dir: &Path) -> MlxResult<Shards> {
    let paths = shard_files(dir);
    if paths.is_empty() {
        return Err(err(dir, "no *.safetensors files"));
    }
    let mut maps = Vec::with_capacity(paths.len());
    let mut tensors = HashMap::new();
    for (shard, path) in paths.iter().enumerate() {
        let file = File::open(path).map_err(|e| err(path, format!("open: {e}")))?;
        // SAFETY: the file is opened read-only and not modified while mapped (the same
        // contract `Gguf::open` makes for a GGUF file).
        let map =
            unsafe { MmapOptions::new().map(&file) }.map_err(|e| err(path, format!("map: {e}")))?;
        parse_header(&map, shard, path, &mut tensors)?;
        // Float tensors kept as stored are borrowed from here, as from a GGUF mapping.
        super::cache::advise_huge(&map);
        maps.push(Arc::new(map));
    }
    Ok(Shards {
        paths,
        maps,
        tensors,
    })
}

fn parse_header(
    map: &[u8],
    shard: usize,
    path: &Path,
    out: &mut HashMap<String, StTensor>,
) -> MlxResult<()> {
    let n = map
        .get(..8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
        .ok_or_else(|| err(path, "shorter than a safetensors header"))?;
    let header = map
        .get(8..8usize.saturating_add(n))
        .ok_or_else(|| err(path, "header length past the end of the file"))?;
    let v: serde_json::Value =
        serde_json::from_slice(header).map_err(|e| err(path, format!("header json: {e}")))?;
    let obj = v
        .as_object()
        .ok_or_else(|| err(path, "header is not a json object"))?;
    let data = 8 + n;
    for (name, t) in obj {
        if name == "__metadata__" {
            continue;
        }
        let bad = |what: &str| err(path, format!("tensor {name}: {what}"));
        let dtype = t
            .get("dtype")
            .and_then(|d| d.as_str())
            .ok_or_else(|| bad("no dtype"))?;
        let dtype = StDtype::parse(dtype).ok_or_else(|| bad(&format!("dtype {dtype}")))?;
        let shape: Vec<u64> = t
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| bad("no shape"))?
            .iter()
            .map(|d| d.as_u64().ok_or_else(|| bad("bad shape")))
            .collect::<MlxResult<_>>()?;
        let offs = t
            .get("data_offsets")
            .and_then(|o| o.as_array())
            .filter(|o| o.len() == 2)
            .ok_or_else(|| bad("no data_offsets"))?;
        let (b, e) = (
            offs[0].as_u64().ok_or_else(|| bad("bad offset"))? as usize,
            offs[1].as_u64().ok_or_else(|| bad("bad offset"))? as usize,
        );
        let elems: u64 = shape.iter().product();
        if e < b || e - b != elems as usize * dtype.size() || data + e > map.len() {
            return Err(bad("data out of bounds or of the wrong size"));
        }
        out.insert(
            name.clone(),
            StTensor {
                dtype,
                shape,
                shard,
                off: data + b,
                len: e - b,
            },
        );
    }
    Ok(())
}
