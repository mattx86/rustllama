//! The re-lay cache: a directory's re-laid tensors written once into a file that every
//! later open maps.
//!
//! Re-laid in memory (one anonymous mapping), a directory's weights were pagefile-backed
//! memory written again at every load, and the safetensors pages read to write them
//! stayed in the process's working set beside them: Qwen3-0.6B-4bit peaked at 1040 MiB
//! where its Q4_0 GGUF peaked at 726. Written into a file, they are page-cache pages as a
//! GGUF's are — borrowed by the loaders under the same zero-copy rules, reclaimable by
//! the OS — and a later open maps the file and never reads the safetensors data.
//!
//! One file a directory, named by a hash of its canonical path, under the binary's cache
//! area ([`set_relay_cache_dir`]; never inside the model directory, which may be
//! read-only or a Hugging Face cache). A 4 KiB header — magic, format, the KEY, the data
//! length, the directory — then the data, tensor `i` at [`DATA_START`] + its offset. The
//! key hashes everything the bytes depend on: the importer's sources (`build.rs`), each
//! weight file's name / size / mtime, `config.json`, and the table of re-laid tensors
//! (name, type, shape, offset, size). A file whose header does not match is rewritten.
//!
//! Writing: under a temporary name, positioned writes from the re-lay's threads (the
//! written pages go to the page cache, not the process's working set), synced, then
//! renamed into place. An opener that loses the rename to another takes the winner's
//! file. Any failure (disk full, a read-only cache area) falls back to the anonymous
//! mapping. `RUSTLLAMA_MLX_RELAY_CACHE=0` turns the cache off; a path puts it there.

use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use memmap2::{Mmap, MmapOptions};

/// Where a cache file's data starts (the header's page).
pub(crate) const DATA_START: u64 = 4096;

const MAGIC: [u8; 8] = *b"RLMXRLY\x01";
const FORMAT: u32 = 1;
const EXT: &str = "rlc";

/// The importer's sources, hashed by `build.rs`.
pub(crate) const SRC_HASH: &str = env!("RUSTLLAMA_MLX_SRC_HASH");

static ROOT: OnceLock<PathBuf> = OnceLock::new();

/// Set the directory the re-lay caches live in (the binary's cache area). Without it —
/// a library caller, a test — directories re-lay into memory. First call wins.
pub fn set_relay_cache_dir(dir: PathBuf) {
    let _ = ROOT.set(dir);
}

/// The cache directory in force: `RUSTLLAMA_MLX_RELAY_CACHE=0` none, a path that path,
/// else [`set_relay_cache_dir`]'s.
pub(crate) fn root() -> Option<PathBuf> {
    match std::env::var("RUSTLLAMA_MLX_RELAY_CACHE") {
        Ok(v) if matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "off") => None,
        Ok(v) if !v.is_empty() && v != "1" => Some(PathBuf::from(v)),
        _ => ROOT.get().cloned(),
    }
}

/// FNV-1a, 128 bits.
pub(crate) struct Fnv(pub u128);

impl Fnv {
    pub(crate) fn new() -> Self {
        Fnv(0x6c62_272e_07bb_0142_62b8_2175_6295_c58d)
    }
    pub(crate) fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= u128::from(x);
            self.0 = self
                .0
                .wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
        }
    }
    pub(crate) fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
    pub(crate) fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.bytes(s.as_bytes());
    }
}

fn canonical(dir: &Path) -> PathBuf {
    std::fs::canonicalize(dir)
        .or_else(|_| std::path::absolute(dir))
        .unwrap_or_else(|_| dir.to_path_buf())
}

/// The cache file of `dir` under `root`.
pub(crate) fn file_for(root: &Path, dir: &Path) -> PathBuf {
    let mut h = Fnv::new();
    h.str(&canonical(dir).to_string_lossy());
    root.join(format!("{:032x}.{EXT}", h.0))
}

/// What the key starts from: the format, the importer's sources, each weight file's
/// name, size and mtime, and `config.json`'s bytes. The caller adds the table.
pub(crate) fn key_base(dir: &Path, shard_paths: &[PathBuf]) -> Fnv {
    let mut h = Fnv::new();
    h.bytes(&MAGIC);
    h.u64(u64::from(FORMAT));
    h.str(SRC_HASH);
    for p in shard_paths {
        h.str(
            &p.file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default(),
        );
        let m = std::fs::metadata(p).ok();
        h.u64(m.as_ref().map_or(0, |m| m.len()));
        let mtime = m
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as u64);
        h.u64(mtime);
    }
    h.bytes(&std::fs::read(dir.join("config.json")).unwrap_or_default());
    h
}

fn header(key: u128, total: u64, dir: &Path) -> Vec<u8> {
    let mut h = vec![0u8; DATA_START as usize];
    h[0..8].copy_from_slice(&MAGIC);
    h[8..12].copy_from_slice(&FORMAT.to_le_bytes());
    h[16..32].copy_from_slice(&key.to_le_bytes());
    h[32..40].copy_from_slice(&total.to_le_bytes());
    let d = canonical(dir).to_string_lossy().into_owned();
    if d.len() <= h.len() - 44 {
        h[40..44].copy_from_slice(&(d.len() as u32).to_le_bytes());
        h[44..44 + d.len()].copy_from_slice(d.as_bytes());
    }
    h
}

/// `(key, total, directory)` from a cache file's header; `None` if it is not one.
fn read_header(f: &mut File) -> Option<(u128, u64, String)> {
    let mut h = vec![0u8; DATA_START as usize];
    f.read_exact(&mut h).ok()?;
    if h[0..8] != MAGIC || h[8..12] != FORMAT.to_le_bytes() {
        return None;
    }
    let key = u128::from_le_bytes(h[16..32].try_into().unwrap());
    let total = u64::from_le_bytes(h[32..40].try_into().unwrap());
    let n = u32::from_le_bytes(h[40..44].try_into().unwrap()) as usize;
    let dir = h
        .get(44..44 + n)
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();
    Some((key, total, dir))
}

/// The cache file at `path` mapped, if it holds `key`'s `total` bytes.
pub(crate) fn open_valid(path: &Path, key: u128, total: u64) -> Option<Mmap> {
    let mut f = File::open(path).ok()?;
    if f.metadata().ok()?.len() != DATA_START + total {
        return None;
    }
    let (k, t, _) = read_header(&mut f)?;
    if k != key || t != total {
        return None;
    }
    // SAFETY: the file is opened read-only, and a cache file is never written once it
    // has its name (a rewrite replaces it by rename: a mapping keeps the old file).
    let map = unsafe { MmapOptions::new().map(&f) }.ok()?;
    advise_huge(&map);
    Some(map)
}

/// Advise a weight mapping for 2 MiB page-cache folios, as `Gguf::open` does a GGUF's
/// (Linux; `RUSTLLAMA_HUGE_PAGES=0` leaves it alone).
pub(crate) fn advise_huge(_map: &Mmap) {
    #[cfg(target_os = "linux")]
    if std::env::var("RUSTLLAMA_HUGE_PAGES").map_or(true, |v| v != "0") {
        let _ = _map.advise(memmap2::Advice::HugePage);
    }
}

/// Write the cache file at `path`: the header, then `fill` writes the data (positioned,
/// at [`DATA_START`] + each tensor's offset). Returns the finished file mapped — this
/// writer's, or a concurrent writer's that won the rename.
pub(crate) fn write(
    path: &Path,
    key: u128,
    total: u64,
    dir: &Path,
    fill: impl FnOnce(&File) -> io::Result<()>,
) -> io::Result<Mmap> {
    let root = path
        .parent()
        .ok_or_else(|| io::Error::other("no cache directory"))?;
    std::fs::create_dir_all(root)?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp = path.with_extension(format!("{EXT}.{}-{nanos}.tmp", std::process::id()));
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let res = (|| {
        // The file's full length. NTFS allocates the clusters here, so a full disk fails
        // at once; ext4 / XFS / APFS make a sparse file and the ENOSPC comes from a write
        // in `fill`. Either way the error removes the file and the caller falls back to
        // the anonymous mapping.
        f.set_len(DATA_START + total)?;
        write_all_at(&f, &header(key, total, dir), 0)?;
        fill(&f)?;
        // On disk before it has its name: a crash must not leave a valid header over
        // data never written.
        f.sync_data()
    })();
    drop(f);
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        // Windows refuses to replace a file another process has mapped: the other opener
        // wrote the same bytes first.
        if let Some(m) = open_valid(path, key, total) {
            let _ = std::fs::remove_file(&tmp);
            return Ok(m);
        }
        // Keep ours under its temporary name (swept once stale).
        return open_valid(&tmp, key, total).ok_or(e);
    }
    sweep(root);
    open_valid(path, key, total)
        .ok_or_else(|| io::Error::other("the written file does not read back"))
}

/// Remove what nothing will read again: temporary files a day old (a writer that died),
/// and cache files of directories that no longer exist.
fn sweep(root: &Path) {
    let day = std::time::Duration::from_secs(24 * 3600);
    for e in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let p = e.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.ends_with(".tmp") && name.contains(&format!(".{EXT}.")) {
            let old = e
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > day);
            if old {
                let _ = std::fs::remove_file(&p);
            }
        } else if p.extension().is_some_and(|x| x == EXT) {
            let gone = File::open(&p)
                .ok()
                .and_then(|mut f| read_header(&mut f))
                .is_some_and(|(_, _, d)| !d.is_empty() && !Path::new(&d).exists());
            if gone {
                let _ = std::fs::remove_file(&p);
            }
        }
    }
}

/// Delete `dir`'s cache file (deleting the model). Call it while `dir` still exists (the
/// name hashes its canonical path). Returns the file removed.
pub fn remove_relay_cache(dir: &Path) -> Option<PathBuf> {
    remove_relay_cache_in(&root()?, dir)
}

pub(crate) fn remove_relay_cache_in(root: &Path, dir: &Path) -> Option<PathBuf> {
    let p = file_for(root, dir);
    std::fs::remove_file(&p).ok().map(|_| p)
}

/// Write all of `buf` at `off`.
pub(crate) fn write_all_at(f: &File, buf: &[u8], off: u64) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.write_all_at(buf, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let (mut buf, mut off) = (buf, off);
        while !buf.is_empty() {
            let n = f.seek_write(buf, off)?;
            if n == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
            buf = &buf[n..];
            off += n as u64;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (f, buf, off);
        Err(io::ErrorKind::Unsupported.into())
    }
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn VirtualUnlock(addr: *const core::ffi::c_void, size: usize) -> i32;
}

/// Drop the pages of `map[off ..+ len]` from the process's working set (they stay in
/// the page cache; a later read faults them back in from memory): the safetensors pages
/// a re-lay has finished reading.
pub(crate) fn release(map: &Mmap, off: usize, len: usize) {
    let len = len.min(map.len().saturating_sub(off));
    if len == 0 {
        return;
    }
    #[cfg(unix)]
    // SAFETY: a read-only shared file mapping: MADV_DONTNEED drops the page-table
    // entries, and the next access reads the file's pages again (nothing is lost).
    unsafe {
        let _ = map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, off, len);
    }
    #[cfg(windows)]
    // SAFETY: the range lies inside the mapping. VirtualUnlock on pages that are not
    // locked removes them from the working set (and reports ERROR_NOT_LOCKED).
    unsafe {
        VirtualUnlock(map.as_ptr().add(off).cast(), len);
    }
}
