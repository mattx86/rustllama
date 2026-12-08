//! Owned weight memory on 2 MiB pages.
//!
//! A CPU matvec reads every weight once a token, so its speed is the memory's read
//! bandwidth — and that depends on how the bytes lie in physical memory. On a 10-core
//! Broadwell (Linux, transparent huge pages in `madvise` mode), 3 GB read in
//! expert-sized windows: 4 KiB pages faulted in one after another ~43 GB/s, the same
//! pages faulted interleaved with another allocation ~30, page-cache pages read ahead
//! in small folios ~28, 2 MiB pages ~44 however they were faulted. A model's owned
//! weights are allocated and freed among the loader's temporaries, so they landed in
//! the slow case: Qwen3-4B Q4_K_M decoded 11.0 tok/s on that CPU from the owned copy
//! and 14.9 from the file mapped on 2 MiB page-cache folios. An allocation here is
//! advised `MADV_HUGEPAGE` before a byte of it is written, so its first touch faults
//! whole 2 MiB pages in (Linux; elsewhere it is an ordinary allocation).

use std::mem::MaybeUninit;
use std::sync::Arc;

/// Below this an allocation is not worth advising (it holds no whole 2 MiB page).
pub const HUGE: usize = 2 << 20;

/// Whether weight memory is advised for 2 MiB pages: `RUSTLLAMA_HUGE_PAGES=0` turns
/// it off (here and on the GGUF mapping).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTLLAMA_HUGE_PAGES").map_or(true, |v| v != "0"))
}

/// An uninitialized `len`-byte allocation whose whole 2 MiB pages are advised for
/// transparent huge pages (Linux), none of it touched yet. Write every byte, then
/// `assume_init`.
pub fn alloc_uninit(len: usize) -> Arc<[MaybeUninit<u8>]> {
    #[allow(unused_mut)]
    let mut buf = Arc::<[u8]>::new_uninit_slice(len);
    #[cfg(target_os = "linux")]
    if len >= HUGE && enabled() {
        let dst = Arc::get_mut(&mut buf).expect("a new Arc has one owner");
        let p = dst.as_mut_ptr() as usize;
        let lo = (p + HUGE - 1) & !(HUGE - 1);
        let hi = (p + len) & !(HUGE - 1);
        if hi > lo {
            // SAFETY: advice on whole pages inside this allocation, none written yet;
            // a refusal (THP off) leaves ordinary pages.
            unsafe { libc::madvise(lo as *mut libc::c_void, hi - lo, libc::MADV_HUGEPAGE) };
        }
    }
    buf
}

/// `src` copied into an [`alloc_uninit`] allocation.
pub fn copy(src: &[u8]) -> Arc<[u8]> {
    let mut buf = alloc_uninit(src.len());
    let dst = Arc::get_mut(&mut buf).expect("a new Arc has one owner");
    // SAFETY: `dst` and `src` are equal-length, distinct allocations.
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast(), src.len()) };
    // SAFETY: every byte was written by the copy above.
    unsafe { buf.assume_init() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_keeps_every_byte() {
        for len in [0, 1, 4095, HUGE - 1, HUGE, 3 * HUGE + 777] {
            let src: Vec<u8> = (0..len).map(|i| (i * 131 % 251) as u8).collect();
            assert_eq!(&*copy(&src), &src[..]);
        }
    }
}
