//! Emits `RSL_CPU_KERNEL_HASH` (FNV-1a-64 of `src/*.rs`) for the crate's `KERNEL_HASH`,
//! folded into `rustllama_tuner::kernel_build_id()` like the GPU backends' hashes: a CPU
//! kernel edit re-runs the first-load `tune --validate-kernels` self-heal, so the
//! `cpu:w8a8:*` verdicts are re-graded against the new code. Pure Rust, no toolchain.

use std::path::PathBuf;

fn main() {
    let mut files: Vec<PathBuf> = std::fs::read_dir("src")
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("rs"))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut fold = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    println!("cargo:rerun-if-changed=src");
    for f in &files {
        println!("cargo:rerun-if-changed={}", f.display());
        fold(
            f.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .as_bytes(),
        );
        if let Ok(bytes) = std::fs::read(f) {
            fold(&bytes);
        }
    }
    println!("cargo:rustc-env=RSL_CPU_KERNEL_HASH={h:016x}");
}
