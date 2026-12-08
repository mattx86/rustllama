//! Build script for the SYCL kernel translation unit.
//!
//! In `mock` mode (the default), this is a no-op so the crate compiles
//! without oneAPI installed.
//!
//! In `sycl` mode, we invoke `icx` (the Intel oneAPI compiler) directly
//! to build `cpp/rsl_kernels.cpp` into a `.dll`. The DLL approach is
//! REQUIRED rather than a static `.lib` because Rust's linker
//! (`link.exe`) doesn't understand SYCL's device-code embedding
//! scheme:
//!
//!   - SYCL emits per-kernel device-image descriptors + static
//!     initializers ("registers") in special object-file sections.
//!   - When `link.exe` links a static `.lib` into a Rust exe, those
//!     sections either get dropped or aren't finalized (no
//!     SYCL-aware link step runs over them), and at runtime every
//!     `q.submit` throws `std::bad_alloc` because the SYCL runtime
//!     can't find any device images registered under our kernel
//!     typeids.
//!   - `/WHOLEARCHIVE:` preserves the sections, but doesn't run the
//!     SYCL link finalizer — kernels get dispatched but the
//!     completion-event registry isn't wired, so `q.submit().wait()`
//!     hangs indefinitely.
//!
//! Building as a `.dll` linked by `icx` itself solves both: icx is
//! the SYCL-aware linker, it processes device images correctly, and
//! the resulting `.dll` is a normal Windows DLL that Rust can
//! dynamically link to.
//!
//! Build flow:
//!   1. `icx -fsycl -fsycl-targets=spir64 -shared cpp/rsl_kernels.cpp
//!       -o $OUT_DIR/rsl_kernels.dll`
//!   2. Tell cargo to link against the `.dll`'s import `.lib`.
//!   3. Copy the `.dll` into `target/{profile}/` so the produced exe
//!      can resolve it at runtime (Windows DLL search starts from
//!      the exe's directory).

use rustllama_kernels_common::build_support::{
    self as kc, command_ok, copy_shared_lib_next_to_binaries,
};
use std::path::PathBuf;
use std::process::Command;

fn main() {
    // Real-only crate: on x86_64 the SYCL backend is ALWAYS compiled from
    // the real C++ TU (requires Intel oneAPI `icx`/`icpx` on PATH).
    //
    // Intel oneAPI / SYCL is **x86_64-only** and **never existed on macOS**
    // (no icx/icpx for Apple, any arch). So on any non-x86 target (e.g. an
    // NVIDIA Grace / DGX Spark ARM box) AND on every Mac we instead build a
    // tiny no-op C stub that satisfies the `rsl_*` FFI symbols so the crate
    // LINKS, with `rsl_sycl_device_count()` returning 0 at runtime → the
    // engine sees no SYCL device and runs on CPU + whatever native GPU
    // backend the host has (CUDA on Linux/aarch64, MLX/Metal on Apple
    // Silicon). The Rust `imp` module is pure FFI (extern decls + safe
    // wrappers) and compiles unchanged on any architecture. Runtime
    // selection of SYCL vs CUDA vs MLX vs CPU happens in the engine's
    // startup device detection.
    let out_path = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR set by cargo"));

    println!("cargo:rerun-if-changed=cpp/rsl_kernels.def");
    println!("cargo:rerun-if-changed=build.rs");

    // The IQ codebook tables (`iq_grids.inl`, C++ constexpr arrays generated from
    // rustllama-gguf's sources) and the block format codes (`rsl_formats.h`) the kernel
    // TU includes from OUT_DIR — written on every target so the kernel hash below
    // covers them.
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let iq = kc::IqTables::load(&kc::gguf_src_dir(&manifest));
    let iq_text = iq.write(&kc::IqStyle::SYCL, &out_path.join("iq_grids.inl"));
    let fmt_text = kc::write_formats_header(&out_path);

    // T4: emit RSL_SYCL_KERNEL_HASH on EVERY target (real + stub paths), before the stub
    // early-return below, so the crate's `KERNEL_HASH` const is always defined and the
    // tuner's `kernel_build_id()` self-heals on a kernel edit — of `cpp/*.cpp|hpp`,
    // `include/*.h`, or the generated tables / codes they include.
    let hash = kc::kernel_hash(
        &manifest,
        &[("cpp", &["cpp", "hpp"]), ("include", &["h"])],
        &[iq_text.as_bytes(), fmt_text.as_bytes()],
    );
    println!("cargo:rustc-env=RSL_SYCL_KERNEL_HASH={hash}");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    // Stub the SYCL backend wherever Intel oneAPI cannot exist:
    //   * non-x86_64 (aarch64, …): oneAPI/SYCL is an x86_64-only toolchain.
    //   * macOS on ANY arch: Intel never shipped icx/icpx for macOS, and an
    //     Intel Mac (x86_64) therefore has no SYCL compiler either. Real
    //     compute on a Mac is CPU + the MLX/Metal backend (Apple Silicon);
    //     SYCL is always inert there. Gating macOS here keeps the real
    //     icx/icpx path exclusively on x86_64 Windows/Linux — the platforms
    //     the parent build-verifies — so those builds are byte-for-byte
    //     unchanged (the macOS branch is unreachable unless TARGET_OS==macos).
    if target_arch != "x86_64" || target_os == "macos" {
        build_sycl_stub(&out_path, &target_os, &target_arch);
        return;
    }

    // ---- x86_64: real SYCL C++ backend ----
    // Compile the kernel TU into a shared library using the SYCL-aware
    // compiler as its own linker (see module docs — the DLL/.so route is
    // required so SYCL's device-image registration survives). Windows
    // uses `icx` (MSVC-style driver → `.dll` + import lib); Linux uses
    // `icpx` (GCC-style driver → `.so`). (`target_os` computed above; this
    // point is only reached on x86_64 non-macOS, i.e. Windows or Linux.)
    if target_os == "windows" {
        build_windows(&out_path);
    } else {
        build_unix(&out_path);
    }

    println!("cargo:rerun-if-changed=cpp/rsl_kernels.cpp");
    println!("cargo:rerun-if-changed=cpp/rsl_xmx.hpp");
    println!("cargo:rerun-if-changed=include/rsl_kernels.h");
    println!("cargo:rerun-if-env-changed=ONEAPI_ROOT");
    println!("cargo:rerun-if-env-changed=CMPLR_ROOT");
}

/// Stub targets (non-x86_64, OR macOS on any arch): build a no-op C stub
/// that provides every `rsl_*` FFI symbol the Rust crate references, so it
/// links without Intel oneAPI. oneAPI/SYCL is x86_64-only AND has never
/// existed on macOS (no icx/icpx for Apple), so both the aarch64 hosts
/// (NVIDIA Grace / DGX Spark) and every Mac (Apple Silicon or Intel) take
/// this path. At runtime `rsl_sycl_device_count()` returns 0 → no SYCL
/// device → the engine runs on CPU + (per host) the native CUDA or MLX/Metal
/// backend. The symbol list is read from `cpp/rsl_kernels.def` (the
/// authoritative export set).
///
/// Each symbol is defined as `long long name() { return 0; }`: empty
/// parens accept any caller ABI, and a 0 integer/pointer return is
/// correct for the only functions actually invoked before device_count
/// reports zero devices (the device/stream probes — integer + pointer
/// returns). The kernel entry points are never called when there is no
/// device; they only need to resolve at link time.
///
/// The stub is emitted as a shared library named exactly like the real one
/// (`librsl_kernels.{so,dylib}`) so the crate's `dylib=rsl_kernels` link
/// directive + the copy-beside-binary + release-bundling machinery all apply
/// unchanged. The Mach-O vs ELF differences (see below) are the only reason
/// this branches on `target_os`.
fn build_sycl_stub(out_path: &std::path::Path, target_os: &str, target_arch: &str) {
    let def = std::fs::read_to_string("cpp/rsl_kernels.def")
        .expect("rustllama-kernels-sycl build.rs: read cpp/rsl_kernels.def");
    let mut names: Vec<String> = Vec::new();
    let mut in_exports = false;
    for line in def.lines() {
        let t = line.trim();
        if t.eq_ignore_ascii_case("EXPORTS") {
            in_exports = true;
            continue;
        }
        if !in_exports || t.is_empty() || t.starts_with(';') {
            continue;
        }
        if let Some(name) = t.split_whitespace().next() {
            if name.starts_with("rsl_") {
                names.push(name.to_string());
            }
        }
    }
    assert!(
        !names.is_empty(),
        "rustllama-kernels-sycl build.rs: no rsl_* exports parsed from rsl_kernels.def"
    );

    let mut c = String::with_capacity(16 * 1024);
    c.push_str("/* AUTO-GENERATED by build.rs — no-SYCL stub for targets with no\n");
    c.push_str(" * Intel oneAPI: every non-x86_64 arch (oneAPI is x86_64-only, e.g.\n");
    c.push_str(" * an NVIDIA Grace / DGX Spark aarch64 box) AND macOS on any arch\n");
    c.push_str(" * (Intel never shipped icx/icpx for Apple). These no-op symbols\n");
    c.push_str(" * satisfy the FFI so the crate links; rsl_sycl_device_count()\n");
    c.push_str(" * returns 0 → no SYCL device → the engine runs on CPU + the native\n");
    c.push_str(" * CUDA (Linux/aarch64) or MLX/Metal (Apple Silicon) backend. */\n");
    for n in &names {
        c.push_str("long long ");
        c.push_str(n);
        c.push_str("(){return 0;}\n");
    }
    let stub_c = out_path.join("rsl_kernels_stub.c");
    std::fs::write(&stub_c, c).expect("write rsl_kernels_stub.c");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());

    if target_os == "macos" {
        // ---- Mach-O (macOS): emit a `.dylib`, not a `.so`. ----
        // Apple's linker (ld64) resolves a `dylib=rsl_kernels` directive to
        // `librsl_kernels.dylib` (or `.tbd`) and does NOT search for `.so`,
        // so the ELF path below would fail to link. Mach-O differences vs
        // ELF that this branch handles:
        //   * `-dynamiclib` (not `-shared`) to produce a Mach-O dylib.
        //   * `-install_name @rpath/librsl_kernels.dylib` so the dependent
        //     binary records an @rpath-relative reference; the binary's
        //     `@loader_path` rpath (added below) then resolves it beside
        //     itself — the Mach-O analogue of ELF `$ORIGIN`. release-macos.sh
        //     later rewrites this to `@loader_path/../lib` when it relocates
        //     the dylib into `lib/`.
        //   * `-arch arm64|x86_64` so a cross-arch build (`cargo build
        //     --target {aarch64,x86_64}-apple-darwin`) compiles the stub for
        //     the requested Mac arch, matching what rustc emits.
        let clang_arch = macos_clang_arch(target_arch);
        let dylib_path = out_path.join("librsl_kernels.dylib");
        let status = Command::new(&cc)
            .args(["-O2", "-arch", clang_arch, "-dynamiclib"])
            .args(["-install_name", "@rpath/librsl_kernels.dylib"])
            .arg(&stub_c)
            .arg("-o")
            .arg(&dylib_path)
            .status()
            .unwrap_or_else(|e| {
                panic!("rustllama-kernels-sycl build.rs: failed to invoke C compiler {cc:?} for the macOS SYCL stub: {e}")
            });
        if !status.success() {
            panic!(
                "rustllama-kernels-sycl build.rs: {cc} failed to build the no-op SYCL stub .dylib"
            );
        }
        println!("cargo:rustc-link-search=native={}", out_path.display());
        println!("cargo:rustc-link-lib=dylib=rsl_kernels");
        // Resolve `librsl_kernels.dylib` beside the executable at runtime
        // (Apple's analogue of Linux `$ORIGIN`).
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
        copy_shared_lib_next_to_binaries(out_path, "librsl_kernels.dylib");
        return;
    }

    // ---- ELF (non-x86_64 Linux, e.g. aarch64): emit a `.so`. ----
    // Named exactly like the real one so the same `dylib=rsl_kernels` link
    // directive + `$ORIGIN` rpath + copy-beside-binary machinery apply
    // unchanged.
    let so_path = out_path.join("librsl_kernels.so");
    let status = Command::new(&cc)
        .args(["-O2", "-fPIC", "-shared"])
        .arg(&stub_c)
        .arg("-o")
        .arg(&so_path)
        .status()
        .unwrap_or_else(|e| {
            panic!("rustllama-kernels-sycl build.rs: failed to invoke C compiler {cc:?} for the SYCL stub: {e}")
        });
    if !status.success() {
        panic!("rustllama-kernels-sycl build.rs: {cc} failed to build the no-op SYCL stub .so");
    }

    println!("cargo:rustc-link-search=native={}", out_path.display());
    println!("cargo:rustc-link-lib=dylib=rsl_kernels");
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    copy_shared_lib_next_to_binaries(out_path, "librsl_kernels.so");
}

/// Map a Rust `CARGO_CFG_TARGET_ARCH` to the clang `-arch` name used on
/// macOS: Rust says `aarch64`, Apple's clang says `arm64`; `x86_64` is
/// spelled the same. Only meaningful on a macOS (Mach-O) target.
fn macos_clang_arch(target_arch: &str) -> &'static str {
    match target_arch {
        "aarch64" => "arm64",
        _ => "x86_64",
    }
}

/// Windows: build `rsl_kernels.dll` with `icx` (MSVC-style driver) and
/// link Rust against its import `.lib`. The `.def` file supplies the
/// exports (link.exe won't export our `extern "C"` symbols otherwise).
fn build_windows(out_path: &std::path::Path) {
    let oneapi_root = std::env::var("ONEAPI_ROOT").unwrap_or_else(|_| {
        std::env::var("ONEAPI_ROOT_DEFAULT")
            .unwrap_or_else(|_| "C:\\Program Files (x86)\\Intel\\oneAPI".into())
    });
    if !std::path::Path::new(&oneapi_root).exists() {
        panic!(
            "rustllama-kernels-sycl: ONEAPI_ROOT not found at {oneapi_root:?}. \
             Install Intel oneAPI Base Toolkit 2025.0 or set ONEAPI_ROOT."
        );
    }
    if !command_ok("icx") {
        panic!(
            "rustllama-kernels-sycl: `icx` not on PATH. Source the oneAPI \
             environment first (e.g. via `scripts\\build-env.bat`) and \
             rebuild. ONEAPI_ROOT was resolved to {oneapi_root:?}."
        );
    }

    let dll_path = out_path.join("rsl_kernels.dll");
    let imp_lib = out_path.join("rsl_kernels.lib");
    let pdb_path = out_path.join("rsl_kernels.pdb");

    // Compile + link to .dll in a single icx invocation. By acting as
    // both compiler and linker, icx runs its `clang-linker-wrapper`
    // device-code-link pass and embeds the SYCL kernels correctly into
    // the DLL's data sections + registers them via static initializers
    // that fire on DLL load. Use relative source paths — Windows
    // `\\?\`-prefixed paths from `fs::canonicalize` confuse icx/clang's
    // `#include` resolver; cargo runs the build script with cwd = the
    // crate root, so these resolve correctly.
    let status = Command::new("icx")
        .args([
            "-fsycl",
            "-fsycl-targets=spir64",
            "-O3",
            "/EHsc",
            "-MD",
            "-DRUSTLLAMA_HAS_SYCL",
            "-LD", // produce a .dll (MSVC-style: -LD = build dynamic library)
            "-Iinclude",
            "cpp/rsl_kernels.cpp",
        ])
        .args(xmx_defs())
        .arg(format!("-I{}", out_path.display()))
        .arg(format!("-Fe{}", dll_path.display()))
        .arg(format!("-Fo{}", out_path.join("rsl_kernels.obj").display()))
        // Linker options (icx forwards `-link` args to link.exe). The
        // `.def` file lists every extern "C" function we expose to Rust;
        // without it the DLL has no exports and Rust's link step fails
        // with LNK2019 on every kernel name.
        .arg("-link")
        .arg("/DEF:cpp/rsl_kernels.def")
        .arg(format!("/IMPLIB:{}", imp_lib.display()))
        .arg(format!("/PDB:{}", pdb_path.display()))
        .status()
        .expect("failed to invoke icx as compiler+linker");
    if !status.success() {
        panic!("icx failed to build rsl_kernels.dll");
    }

    println!("cargo:rustc-link-search=native={}", out_path.display());
    println!("cargo:rustc-link-lib=dylib=rsl_kernels");

    // Ensure the oneAPI compiler lib dir is on the search path so the
    // import lib's SYCL-runtime references resolve.
    let compiler_lib = format!("{oneapi_root}\\compiler\\latest\\lib");
    if std::path::Path::new(&compiler_lib).exists() {
        println!("cargo:rustc-link-search=native={compiler_lib}");
    } else if let Ok(entries) = std::fs::read_dir(format!("{oneapi_root}\\compiler")) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let lib = p.join("lib");
                if lib.exists() {
                    println!("cargo:rustc-link-search=native={}", lib.display());
                }
            }
        }
    }

    copy_shared_lib_next_to_binaries(out_path, "rsl_kernels.dll");
}

/// Always emit `-DRSL_SYCL_XMX` so the Intel XMX/DPAS `joint_matrix` bf16 GEMM
/// path in `cpp/rsl_xmx.hpp` is compiled into EVERY SYCL build and is available
/// for the runtime on-device self-check (`tune --validate-kernels`) to validate
/// — there is no build-time or runtime env gate. Safe on non-XMX dev GPUs (Iris
/// Xe, Xe-LP): the kernels target `spir64` (JIT SPIR-V, see `build_unix`/
/// `build_windows`), so the `joint_matrix` code lowers to generic SPIR-V and is
/// only JIT-compiled + launched when the device is XMX-capable AND the verdict
/// enables it; on Xe-LP it is never launched. The extern "C" entry's symbol set
/// / `.def` is unchanged (the `sk::xmx_available` probe still guards dispatch).
fn xmx_defs() -> Vec<&'static str> {
    vec!["-DRSL_SYCL_XMX"]
}

/// Linux: build `librsl_kernels.so` with `icpx` (GCC-style DPC++ driver;
/// falls back to `icx`) acting as its own SYCL-aware linker. `extern "C"`
/// symbols are exported by default under default visibility, so no `.def`
/// / version script is needed. An `$ORIGIN` rpath lets the produced
/// binary find the `.so` beside itself, matching Windows' DLL search.
fn build_unix(out_path: &std::path::Path) {
    let oneapi_root =
        std::env::var("ONEAPI_ROOT").unwrap_or_else(|_| "/opt/intel/oneapi".to_string());
    if !std::path::Path::new(&oneapi_root).exists() {
        panic!(
            "rustllama-kernels-sycl: ONEAPI_ROOT not found at {oneapi_root:?}. \
             Install Intel oneAPI Base Toolkit or set ONEAPI_ROOT (Linux \
             default /opt/intel/oneapi); source setvars.sh so icpx is on PATH."
        );
    }
    // Prefer the C++ driver `icpx`; fall back to `icx`.
    let cxx = if command_ok("icpx") {
        "icpx"
    } else if command_ok("icx") {
        "icx"
    } else {
        panic!(
            "rustllama-kernels-sycl: neither `icpx` nor `icx` on PATH. Source \
             the oneAPI environment (`. {oneapi_root}/setvars.sh`) and rebuild."
        );
    };

    let so_path = out_path.join("librsl_kernels.so");
    let status = Command::new(cxx)
        .args([
            "-fsycl",
            "-fsycl-targets=spir64",
            "-O3",
            "-fPIC",
            "-shared",
            "-fvisibility=default",
            "-DRUSTLLAMA_HAS_SYCL",
            "-Iinclude",
            "cpp/rsl_kernels.cpp",
        ])
        .args(xmx_defs())
        .arg(format!("-I{}", out_path.display()))
        .arg("-o")
        .arg(&so_path)
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke {cxx} as compiler+linker: {e}"));
    if !status.success() {
        panic!("{cxx} failed to build librsl_kernels.so");
    }

    println!("cargo:rustc-link-search=native={}", out_path.display());
    println!("cargo:rustc-link-lib=dylib=rsl_kernels");

    // oneAPI runtime lib dir(s) (libsycl.so etc.) so the linker can
    // resolve our `.so`'s transitive SYCL-runtime references.
    for cand in [
        format!("{oneapi_root}/compiler/latest/lib"),
        format!("{oneapi_root}/compiler/latest/linux/lib"),
    ] {
        if std::path::Path::new(&cand).exists() {
            println!("cargo:rustc-link-search=native={cand}");
        }
    }
    // Resolve `librsl_kernels.so` beside the executable at runtime.
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");

    copy_shared_lib_next_to_binaries(out_path, "librsl_kernels.so");
}
