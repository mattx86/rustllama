//! A hash of the safetensors importer's sources, for the re-lay cache's key
//! (`src/mlx/cache.rs`): a change to how any byte is re-laid makes every cache file
//! stale, with no version number to remember to bump.

fn main() {
    const SOURCES: &[&str] = &[
        "src/mlx/mod.rs",
        "src/mlx/relay.rs",
        "src/mlx/names.rs",
        "src/mlx/config.rs",
        "src/mlx/st.rs",
        "src/mlx/cache.rs",
        "src/ma.rs",
    ];
    // FNV-1a 64.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in SOURCES {
        println!("cargo:rerun-if-changed={p}");
        for b in std::fs::read(p).unwrap_or_default() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    println!("cargo:rustc-env=RUSTLLAMA_MLX_SRC_HASH={h:016x}");
}
