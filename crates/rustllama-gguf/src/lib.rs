//! GGUF v3 reader.
//!
//! Parses the header, metadata key-value section, and tensor info table of a
//! GGUF file, then mmap-backs the tensor data so callers can borrow slices
//! without copying. Quantization decoders live in [`dequant`].

#![forbid(unsafe_op_in_unsafe_fn)]

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use memmap2::{Mmap, MmapOptions};

// Encode-side modules sit behind the default-on `encoder` feature —
// the slim server build (`--no-default-features`) drops them. The
// decode side (dequant/parse/iq1_grid/imatrix) stays unconditional:
// loading models always needs it, and the shared IQ grids in
// `iq1_grid` are read by `dequant` too.
#[cfg(feature = "encoder")]
pub mod apex;
pub mod dequant;
#[cfg(feature = "encoder")]
pub mod encode;
#[cfg(feature = "encoder")]
pub mod encode_iq;
#[cfg(feature = "encoder")]
pub mod encode_iq_vec;
#[cfg(feature = "encoder")]
pub mod encode_k;
#[cfg(feature = "encoder")]
pub mod encode_mx;
#[cfg(feature = "encoder")]
pub mod encode_t;
pub mod imatrix;
pub mod iq1_grid;
#[cfg(feature = "encoder")]
pub mod iq_gpu;
pub mod ma;
pub mod mlx;
mod parse;
#[cfg(feature = "encoder")]
pub mod quantize;
#[cfg(feature = "encoder")]
pub mod recipe;
#[cfg(feature = "synth")]
pub mod synth;
#[cfg(feature = "encoder")]
pub mod write;

pub use parse::{GgmlType, MetadataValue};

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("io error reading {path:?}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("unexpected eof at offset {offset} (need {need} bytes)")]
    UnexpectedEof { offset: usize, need: usize },
    #[error("bad magic: expected b\"GGUF\", got {0:?}")]
    BadMagic([u8; 4]),
    #[error("unsupported gguf version {0}; rustllama supports v3")]
    UnsupportedVersion(u32),
    #[error("unknown metadata value type id {0}")]
    UnknownMetadataType(u32),
    #[error("unknown ggml type id {0}")]
    UnknownGgmlType(u32),
    #[error("invalid general.alignment {0}: must be a non-zero power of two")]
    InvalidAlignment(u64),
    #[error("string at offset {offset} is not valid utf-8: {source}")]
    BadUtf8 {
        offset: usize,
        #[source]
        source: std::str::Utf8Error,
    },
    #[error("tensor data for {name} would extend past end of file (offset {offset}, size {size}, file {file_size})")]
    TensorOutOfBounds {
        name: String,
        offset: u64,
        size: u64,
        file_size: u64,
    },
    #[error("split gguf {path:?}: {msg}")]
    Split { path: PathBuf, msg: String },
    /// A safetensors model directory the importer cannot read ([`mlx`]).
    #[error("safetensors model dir {path:?}: {msg}")]
    Import { path: PathBuf, msg: String },
}

pub type Result<T> = std::result::Result<T, GgufError>;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    /// Offset of this tensor's data, relative to the start of the tensor-data
    /// region (i.e. after metadata + tensor-info table + alignment padding).
    pub rel_offset: u64,
    /// Absolute byte offset in the mmap.
    pub abs_offset: u64,
    /// Size in bytes occupied by this tensor's data.
    pub byte_size: u64,
    /// The file of a split GGUF (`<name>-0000k-of-0000n.gguf`) holding the data: 0 for
    /// the first file or an unsplit one. `abs_offset` is into that file's mapping.
    pub shard: usize,
}

impl TensorInfo {
    /// Number of elements in this tensor.
    pub fn element_count(&self) -> u64 {
        self.dims.iter().copied().product()
    }
}

/// Every GGUF mapping that is still alive (weak), so a device backend that can bind
/// mapped bytes in place (Metal's no-copy buffers) can find the mapping a weight's bytes
/// lie in, and keep it alive while it does ([`mapping_containing`]).
static LIVE_MAPPINGS: Mutex<Vec<Weak<Mmap>>> = Mutex::new(Vec::new());

fn note_live_mapping(m: &Arc<Mmap>) {
    let mut v = LIVE_MAPPINGS.lock().unwrap_or_else(|e| e.into_inner());
    v.retain(|w| w.strong_count() > 0);
    v.push(Arc::downgrade(m));
}

/// The live GGUF mapping that holds host bytes `[ptr, ptr + len)`, or `None` (bytes of a
/// heap copy, or of a mapping already dropped). The returned handle keeps the mapping
/// alive.
pub fn mapping_containing(
    ptr: *const u8,
    len: usize,
) -> Option<Arc<dyn AsRef<[u8]> + Send + Sync>> {
    let p = ptr as usize;
    let e = p.checked_add(len)?;
    let v = LIVE_MAPPINGS.lock().unwrap_or_else(|e| e.into_inner());
    v.iter().filter_map(Weak::upgrade).find_map(|m| {
        let b = m.as_ptr() as usize;
        let inside = p >= b && e <= b + m.len();
        inside.then_some(m as Arc<dyn AsRef<[u8]> + Send + Sync>)
    })
}

/// Parsed GGUF file. Holds an [`Mmap`] of the file and indexes into it.
///
/// A SPLIT model (`<name>-00001-of-00003.gguf`, ...: the metadata in the first file, the
/// tensors spread over all of them, each file a GGUF of its own with `split.no` /
/// `split.count`) opens as one: every file is mapped, and each tensor records the file
/// that holds it ([`TensorInfo::shard`]). Opening any of the files opens the whole set.
pub struct Gguf {
    path: PathBuf,
    /// One mapping per file (index = [`TensorInfo::shard`]; one for an unsplit model).
    /// `Arc` so zero-copy tensors (`Tensor::from_gguf_borrowed`) can hold clones that
    /// keep a mapping alive after the `Gguf` itself is dropped.
    mmaps: Vec<Arc<Mmap>>,
    /// The other files of a split model, in order (empty for an unsplit one).
    shard_paths: Vec<PathBuf>,
    version: u32,
    alignment: u64,
    metadata: Vec<(String, MetadataValue)>,
    tensors: Vec<TensorInfo>,
    data_start: u64,
    /// A safetensors directory's re-laid tensors ([`mlx`]), the data of shard
    /// `mmaps.len()`: mapped and written on first access to it.
    built: Option<Arc<mlx::Built>>,
}

impl Gguf {
    /// Open and parse a GGUF file. Lazy: tensor *data* is not touched, only
    /// the header / metadata / tensor-info table.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        // A Hugging Face / MLX safetensors directory opens as a virtual GGUF.
        if path.is_dir() {
            return mlx::open_dir(&path);
        }
        // A later file of a split model opens the set from its first file.
        let path = match split_name(&path) {
            Some((_, no, _)) if no != 1 => split_sibling(&path, 1).unwrap_or(path),
            _ => path,
        };
        let (mmap, parsed) = map_and_parse(&path)?;
        let mmap = Arc::new(mmap);
        note_live_mapping(&mmap);
        let mut out = Self {
            path,
            mmaps: vec![mmap],
            shard_paths: Vec::new(),
            version: parsed.version,
            alignment: parsed.alignment,
            metadata: parsed.metadata,
            tensors: parsed.tensors,
            data_start: parsed.data_start,
            built: None,
        };
        let count = meta_uint(&out.metadata, "split.count").unwrap_or(1);
        if count > 1 {
            out.open_shards(count as usize)?;
        }
        Ok(out)
    }

    /// A GGUF assembled in memory (a safetensors directory, [`mlx`]): `mmaps` are the
    /// safetensors files (tensors read in place), `built` the re-laid rest (shard
    /// `mmaps.len()`); `path` is the directory.
    pub(crate) fn from_virtual(
        path: PathBuf,
        mmaps: Vec<Arc<Mmap>>,
        shard_paths: Vec<PathBuf>,
        metadata: Vec<(String, MetadataValue)>,
        tensors: Vec<TensorInfo>,
        built: Option<Arc<mlx::Built>>,
    ) -> Self {
        for m in &mmaps {
            note_live_mapping(m);
        }
        Self {
            path,
            mmaps,
            shard_paths,
            version: 3,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            metadata,
            tensors,
            data_start: 0,
            built,
        }
    }

    /// The mapping holding shard `shard`'s data (a virtual GGUF's built shard is
    /// written here, on first use).
    fn shard_map(&self, shard: usize) -> Option<&Arc<Mmap>> {
        match self.mmaps.get(shard) {
            Some(m) => Some(m),
            None if shard == self.mmaps.len() => self.built.as_ref().map(|b| b.map()),
            None => None,
        }
    }

    /// Map and index files 2..=`count` of a split model.
    fn open_shards(&mut self, count: usize) -> Result<()> {
        let err = |path: &Path, msg: String| GgufError::Split {
            path: path.to_path_buf(),
            msg,
        };
        if meta_uint(&self.metadata, "split.no").unwrap_or(0) != 0 {
            return Err(err(&self.path, "not the first file of the split".into()));
        }
        let Some((_, 1, n)) = split_name(&self.path) else {
            return Err(err(
                &self.path,
                format!(
                    "split.count = {count}, but the name is not <name>-00001-of-{count:05}.gguf"
                ),
            ));
        };
        if n != count {
            return Err(err(
                &self.path,
                format!("split.count = {count}, the name says {n}"),
            ));
        }
        for i in 2..=count {
            let p = split_sibling(&self.path, i).expect("named as a split");
            let (mmap, parsed) = map_and_parse(&p)?;
            let no = meta_uint(&parsed.metadata, "split.no");
            if no != Some(i as u64 - 1) {
                return Err(err(&p, format!("split.no = {no:?}, expected {}", i - 1)));
            }
            self.tensors.extend(parsed.tensors.into_iter().map(|mut t| {
                t.shard = i - 1;
                t
            }));
            let mmap = Arc::new(mmap);
            note_live_mapping(&mmap);
            self.mmaps.push(mmap);
            self.shard_paths.push(p);
        }
        if let Some(total) = meta_uint(&self.metadata, "split.tensors.count") {
            if total != self.tensors.len() as u64 {
                return Err(err(
                    &self.path,
                    format!(
                        "split.tensors.count = {total}, the files hold {}",
                        self.tensors.len()
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Map one GGUF file and parse its header; every tensor's data must lie inside it.
fn map_and_parse(path: &Path) -> Result<(Mmap, parse::Parsed)> {
    let file = File::open(path).map_err(|source| GgufError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    // SAFETY: We hold the File open for the lifetime of the Mmap, and we
    // promise not to modify the file while it is mapped.
    let mmap = unsafe { MmapOptions::new().map(&file) }.map_err(|source| GgufError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    // Read ahead in 2 MiB page-cache folios, each mapped by one page-table entry,
    // where the filesystem keeps large folios (ext4 from Linux 6.16, XFS): weights
    // the CPU computes from this mapping read ~30% faster than from small folios
    // scattered in physical memory (a 10-core Broadwell: ~44 vs ~28 GB/s; a MoE
    // model's host experts decoded 80 -> 90 tok/s). The folios outlive the process,
    // so a later load maps them at once. Only advice: ignored where unsupported.
    // `RUSTLLAMA_HUGE_PAGES=0` leaves the mapping alone.
    #[cfg(target_os = "linux")]
    if std::env::var("RUSTLLAMA_HUGE_PAGES").map_or(true, |v| v != "0") {
        let _ = mmap.advise(memmap2::Advice::HugePage);
    }

    let parsed = parse::parse(&mmap)?;
    let file_size = mmap.len() as u64;
    for t in &parsed.tensors {
        let end =
            t.abs_offset
                .checked_add(t.byte_size)
                .ok_or_else(|| GgufError::TensorOutOfBounds {
                    name: t.name.clone(),
                    offset: t.abs_offset,
                    size: t.byte_size,
                    file_size,
                })?;
        if end > file_size {
            return Err(GgufError::TensorOutOfBounds {
                name: t.name.clone(),
                offset: t.abs_offset,
                size: t.byte_size,
                file_size,
            });
        }
    }
    Ok((mmap, parsed))
}

/// An unsigned integer metadata value of any width (`split.*` keys are u16 / i32).
fn meta_uint(metadata: &[(String, MetadataValue)], key: &str) -> Option<u64> {
    match metadata.iter().find(|(k, _)| k == key)?.1 {
        MetadataValue::U8(v) => Some(v as u64),
        MetadataValue::U16(v) => Some(v as u64),
        MetadataValue::U32(v) => Some(v as u64),
        MetadataValue::U64(v) => Some(v),
        MetadataValue::I8(v) if v >= 0 => Some(v as u64),
        MetadataValue::I16(v) if v >= 0 => Some(v as u64),
        MetadataValue::I32(v) if v >= 0 => Some(v as u64),
        MetadataValue::I64(v) if v >= 0 => Some(v as u64),
        _ => None,
    }
}

/// `(stem, k, n)` for a file named `<stem>-0000k-of-0000n.gguf` (the split naming:
/// five digits each, 1 <= k <= n).
pub fn split_name(path: &Path) -> Option<(String, usize, usize)> {
    let name = path.file_name()?.to_str()?;
    let base = name.strip_suffix(".gguf")?;
    let (head, n) = base.rsplit_once("-of-")?;
    let (stem, k) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(k) || !digits(n) {
        return None;
    }
    let (k, n): (usize, usize) = (k.parse().ok()?, n.parse().ok()?);
    (1..=n).contains(&k).then(|| (stem.to_string(), k, n))
}

/// Whether `path` is a model DIRECTORY that [`Gguf::open`] does not read: one only the
/// safetensors loaders take (an AWQ / GPTQ export, a dir with no `tokenizer.json`).
/// A directory the [`mlx`] importer reads is a GGUF to every caller.
pub fn is_non_gguf_dir(path: &Path) -> bool {
    path.is_dir() && !mlx::is_model_dir(path)
}

/// Bytes on disk of the model at `path`: the file's size, or for a file of a split set
/// the sum over the set's files that exist (no header is read). 0 where unreadable.
pub fn model_file_bytes(path: &Path) -> u64 {
    if path.is_dir() {
        return mlx::dir_weight_bytes(path);
    }
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    match split_name(path) {
        Some((_, _, n)) => (1..=n)
            .filter_map(|k| split_sibling(path, k))
            .map(|p| size(&p))
            .sum(),
        None => size(path),
    }
}

/// The files of the model at `path` that exist: every file of its split set, or the
/// file alone, or a model directory's own files ([`mlx::dir_model_files`]). What
/// deleting the model removes.
pub fn model_files(path: &Path) -> Vec<PathBuf> {
    if path.is_dir() {
        return mlx::dir_model_files(path);
    }
    match split_name(path) {
        Some((_, _, n)) => (1..=n)
            .filter_map(|k| split_sibling(path, k))
            .filter(|p| p.exists())
            .collect(),
        None => vec![path.to_path_buf()],
    }
}

/// Whether `path` is a later file (2..=n) of a split set: not a model of its own, only
/// part of the set its first file opens.
pub fn is_later_split_file(path: &Path) -> bool {
    matches!(split_name(path), Some((_, k, _)) if k > 1)
}

/// The path of file `k` of the split set `path` belongs to.
pub fn split_sibling(path: &Path, k: usize) -> Option<PathBuf> {
    let (stem, _, n) = split_name(path)?;
    (1..=n)
        .contains(&k)
        .then(|| path.with_file_name(format!("{stem}-{k:05}-of-{n:05}.gguf")))
}

impl Gguf {
    /// The first (or only) file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Every file of the model: the first, then a split model's others in order.
    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        std::iter::once(self.path.as_path()).chain(self.shard_paths.iter().map(|p| p.as_path()))
    }

    /// Total bytes of the model's files.
    pub fn file_bytes(&self) -> u64 {
        self.mmaps.iter().map(|m| m.len() as u64).sum::<u64>()
            + self.built.as_ref().map_or(0, |b| b.len())
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn metadata(&self) -> &[(String, MetadataValue)] {
        &self.metadata
    }

    pub fn metadata_get(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Borrow the raw bytes of a tensor's data region in the mmap.
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let info = self.tensor(name)?;
        let start = info.abs_offset as usize;
        let end = start + info.byte_size as usize;
        self.shard_map(info.shard)?.get(start..end)
    }

    /// Type-erased handle to the mapping of the file holding `info`'s data, for
    /// zero-copy tensor loads (`Tensor::from_gguf_borrowed`: the tensor is the window
    /// `info.abs_offset ..+ info.byte_size` of it). Cloning the returned `Arc` keeps
    /// the file mapping alive independently of this `Gguf`, so borrowed tensors stay
    /// valid after `drop(gguf)`.
    pub fn mmap_backing(&self, info: &TensorInfo) -> Arc<dyn AsRef<[u8]> + Send + Sync> {
        self.shard_map(info.shard)
            .expect("tensor shard out of range")
            .clone()
    }

    /// Architecture identifier from the `general.architecture` metadata key.
    pub fn architecture(&self) -> Option<&str> {
        match self.metadata_get("general.architecture")? {
            MetadataValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn data_start(&self) -> u64 {
        self.data_start
    }
}

impl std::fmt::Debug for Gguf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gguf")
            .field("path", &self.path)
            .field("files", &self.mmaps.len())
            .field("built_bytes", &self.built.as_ref().map_or(0, |b| b.len()))
            .field("version", &self.version)
            .field("alignment", &self.alignment)
            .field("n_metadata", &self.metadata.len())
            .field("n_tensors", &self.tensors.len())
            .field("data_start", &self.data_start)
            .finish()
    }
}
