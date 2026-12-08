//! Host weights the CPU reads every token, on 2 MiB pages.
//!
//! The MoE expert placement's host layers run their routed experts on the CPU straight
//! from the GGUF mapping. From small page-cache folios, scattered in physical memory,
//! those matvecs stopped at ~28 GB/s on a 10-core Broadwell whose 2 MiB pages read at
//! ~44 (see `rustllama_tensor::huge`). Two ways onto 2 MiB pages:
//!
//! * IN PLACE ([`map_file_huge`], Linux): where the filesystem keeps large page-cache
//!   folios (ext4 from Linux 6.16, XFS), a file mapping advised `MADV_HUGEPAGE` reads
//!   ahead in 2 MiB folios and maps each one with a single PMD entry (the GGUF loader
//!   advises its whole mapping). The pages stay file-backed — shared, reclaimable, no
//!   memory added — and the folios outlive the process: the next load maps them at
//!   once. A range the cache already holds in small folios (read before the advice) is
//!   dropped from the cache and read again.
//! * A COPY ([`huge_page_copy`]): anonymous memory advised before a byte is written.
//!   The same speed, but the bytes become anonymous memory: the fallback where the
//!   in-place form does not take.

use std::sync::Arc;

const HUGE: usize = rustllama_tensor::huge::HUGE;

/// The whole 2 MiB pages inside `[p, p + n)`, if any.
#[cfg(target_os = "linux")]
fn interior(p: usize, n: usize) -> Option<(usize, usize)> {
    let lo = p.checked_add(HUGE - 1)? & !(HUGE - 1);
    let hi = p.checked_add(n)? & !(HUGE - 1);
    (hi > lo).then_some((lo, hi))
}

/// `src` copied into a [`rustllama_tensor::huge::alloc_uninit`] allocation (2 MiB pages
/// on Linux) across the rayon pool: a MoE layer's experts are hundreds of MiB.
pub fn huge_page_copy(src: &[u8]) -> Arc<[u8]> {
    use rayon::prelude::*;
    let mut buf = rustllama_tensor::huge::alloc_uninit(src.len());
    let dst = Arc::get_mut(&mut buf).expect("a new Arc has one owner");
    dst.par_chunks_mut(HUGE)
        .zip(src.par_chunks(HUGE))
        .for_each(|(d, s)| {
            // SAFETY: `d` and `s` are equal-length chunks of distinct allocations.
            unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), d.as_mut_ptr().cast(), s.len()) }
        });
    // SAFETY: every byte was written by the copy above.
    unsafe { buf.assume_init() }
}

/// One mapping of this process, from `/proc/self/smaps`.
#[cfg(target_os = "linux")]
#[derive(Debug, Default)]
struct Vma {
    start: usize,
    end: usize,
    /// File offset of `start`.
    offset: u64,
    writable: bool,
    inode: u64,
    /// The mapped file (`None`: anonymous, or a file since deleted).
    path: Option<String>,
    pmd_kb: u64,
    anon_kb: u64,
}

#[cfg(target_os = "linux")]
fn self_vmas() -> Vec<Vma> {
    let Ok(text) = std::fs::read_to_string("/proc/self/smaps") else {
        return Vec::new();
    };
    let mut out: Vec<Vma> = Vec::new();
    for line in text.lines() {
        // A mapping's header: "start-end perms offset dev inode [path]".
        if let Some(v) = vma_header(line) {
            out.push(v);
            continue;
        }
        let Some(v) = out.last_mut() else { continue };
        let mut it = line.split_ascii_whitespace();
        let (Some(key), Some(kb)) = (it.next(), it.next().and_then(|n| n.parse::<u64>().ok()))
        else {
            continue;
        };
        match key {
            "FilePmdMapped:" => v.pmd_kb = kb,
            "Anonymous:" => v.anon_kb = kb,
            _ => {}
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn vma_header(line: &str) -> Option<Vma> {
    let mut rest = line;
    let mut f = [""; 5];
    for slot in &mut f {
        rest = rest.trim_start();
        let end = rest.find(' ').unwrap_or(rest.len());
        *slot = &rest[..end];
        rest = &rest[end..];
    }
    let (a, b) = f[0].split_once('-')?;
    let path = rest.trim();
    Some(Vma {
        start: usize::from_str_radix(a, 16).ok()?,
        end: usize::from_str_radix(b, 16).ok()?,
        writable: f[1].as_bytes().get(1) == Some(&b'w'),
        offset: u64::from_str_radix(f[2], 16).ok()?,
        inode: f[4].parse().ok()?,
        path: (path.starts_with('/') && !path.ends_with(" (deleted)")).then(|| path.to_string()),
        ..Default::default()
    })
}

/// Whether every mapping covering `[a, b)` (the advice splits them at its 2 MiB
/// edges) is mapped huge — 90% of it by PMD entries, the rest at most a mapping's
/// unpopulated edge.
#[cfg(target_os = "linux")]
fn mapped_huge(vmas: &[Vma], a: usize, b: usize) -> bool {
    let mut seen = false;
    for v in vmas.iter().filter(|v| v.start < b && v.end > a) {
        seen = true;
        if v.pmd_kb * 1024 < (v.end - v.start) as u64 / 10 * 9 {
            return false;
        }
    }
    seen
}

/// Fault `[a, b)` in for reading (where it is advised huge and not cached, the
/// readahead reads it in 2 MiB folios).
#[cfg(target_os = "linux")]
fn populate(a: usize, b: usize) {
    // SAFETY: `[a, b)` lies inside a live read-only mapping; POPULATE_READ only faults.
    if unsafe { libc::madvise(a as *mut libc::c_void, b - a, libc::MADV_POPULATE_READ) } != 0 {
        // Before Linux 5.14: touch a byte a page.
        for p in (a..b).step_by(4096) {
            // SAFETY: as above; a read of mapped memory.
            unsafe { std::ptr::read_volatile(p as *const u8) };
        }
    }
}

/// Drop `[a, b)`'s pages from this process and its clean folios from the page cache,
/// so the next fault reads it again under the huge-page advice. Only for a read-only
/// mapping of a file that is still there, with no private (copy-on-write) pages — the
/// one case where dropping the mapping's pages loses nothing. Folios another mapping
/// still holds stay cached (and the range stays on small pages).
#[cfg(target_os = "linux")]
fn evict(vmas: &[Vma], a: usize, b: usize) {
    use std::os::unix::fs::MetadataExt;
    for v in vmas.iter().filter(|v| v.start < b && v.end > a) {
        let (Some(path), false, 0) = (v.path.as_deref(), v.writable, v.anon_kb) else {
            continue;
        };
        let Ok(file) = std::fs::File::open(path) else {
            continue;
        };
        if file.metadata().map_or(true, |m| m.ino() != v.inode) {
            continue; // replaced since it was mapped
        }
        let (x, y) = (a.max(v.start), b.min(v.end));
        let off = v.offset + (x - v.start) as u64;
        // SAFETY: a read-only file mapping with no anonymous pages: dropping its pages
        // only makes the next access fault them in from the file again.
        unsafe { libc::madvise(x as *mut libc::c_void, y - x, libc::MADV_DONTNEED) };
        // SAFETY: an advice on an open descriptor; it only drops clean, unmapped folios.
        unsafe {
            libc::posix_fadvise(
                std::os::unix::io::AsRawFd::as_raw_fd(&file),
                off as libc::off_t,
                (y - x) as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            )
        };
    }
}

/// Map each `(address, length)` range — inside read-only file mappings — from 2 MiB
/// page-cache folios where the kernel can (module docs): advise the range's whole
/// 2 MiB pages `MADV_HUGEPAGE` and fault them in; where they still come up on small
/// pages, drop them from the cache and read them again. Returns, per range, whether
/// its whole 2 MiB pages are now mapped huge (`true` for a range with none — its few
/// edge pages are not worth a copy). Elsewhere than Linux: all `false`.
pub fn map_file_huge(ranges: &[(usize, usize)]) -> Vec<bool> {
    #[cfg(target_os = "linux")]
    {
        use rayon::prelude::*;
        let iv: Vec<Option<(usize, usize)>> = ranges.iter().map(|&(p, n)| interior(p, n)).collect();
        // Fault in 64 MiB pieces across the pool: a cold range is read from disk.
        let pieces = |rs: &[(usize, usize)]| -> Vec<(usize, usize)> {
            rs.iter()
                .flat_map(|&(a, b)| {
                    (a..b)
                        .step_by(32 * HUGE)
                        .map(move |x| (x, b.min(x + 32 * HUGE)))
                })
                .collect()
        };
        let all: Vec<(usize, usize)> = iv.iter().flatten().copied().collect();
        for &(a, b) in &all {
            // SAFETY: an advice on whole pages of a live mapping.
            unsafe { libc::madvise(a as *mut libc::c_void, b - a, libc::MADV_HUGEPAGE) };
        }
        pieces(&all).par_iter().for_each(|&(a, b)| populate(a, b));
        let vmas = self_vmas();
        let small: Vec<(usize, usize)> = all
            .iter()
            .copied()
            .filter(|&(a, b)| !mapped_huge(&vmas, a, b))
            .collect();
        let vmas = if small.is_empty() {
            vmas
        } else {
            for &(a, b) in &small {
                evict(&vmas, a, b);
            }
            pieces(&small).par_iter().for_each(|&(a, b)| populate(a, b));
            self_vmas()
        };
        iv.iter()
            .map(|r| r.is_none_or(|(a, b)| mapped_huge(&vmas, a, b)))
            .collect()
    }
    #[cfg(not(target_os = "linux"))]
    {
        vec![false; ranges.len()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn interior_is_the_whole_huge_pages() {
        assert_eq!(interior(HUGE, 3 * HUGE), Some((HUGE, 4 * HUGE)));
        assert_eq!(interior(HUGE + 1, 3 * HUGE), Some((2 * HUGE, 4 * HUGE)));
        assert_eq!(interior(HUGE + 1, HUGE), None);
        assert_eq!(interior(0, 0), None);
    }

    #[test]
    fn huge_page_copy_copies_every_byte() {
        let src: Vec<u8> = (0..(5 * HUGE + 12345))
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        assert_eq!(&*huge_page_copy(&src), &src[..]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn smaps_header_parses() {
        let v =
            vma_header("7f0000200000-7f0000600000 r--s 00400000 fd:00 1234567    /models/a b.gguf")
                .expect("header");
        assert_eq!(
            (v.start, v.end, v.offset, v.inode),
            (0x7f0000200000, 0x7f0000600000, 0x400000, 1234567)
        );
        assert!(!v.writable);
        assert_eq!(v.path.as_deref(), Some("/models/a b.gguf"));
        assert!(vma_header("Rss:                 123 kB").is_none());
        let d =
            vma_header("7f0000200000-7f0000600000 r--p 00000000 fd:00 99 /x (deleted)").unwrap();
        assert!(d.path.is_none());
    }
}
