//! Build script for the CUDA kernel translation unit.
//!
//! This crate always compiles the real kernels (no mock) — it's an
//! optional `cuda`-backend dependency, so it's only ever built where the
//! CUDA toolkit is present. `nvcc` compiles `cuda/rsl_cuda.cu` into a
//! STATIC library linked into the binary, together with the static CUDA
//! runtime (`cudart_static`). The device code (PTX/cubin fatbin) is
//! embedded in the object, so the kernels are "compiled in"; the only
//! remaining runtime dependency is the NVIDIA driver (`libcuda`), which is
//! present on any NVIDIA host. `--whole-archive` preserves nvcc's fatbin
//! registration initializers, which a plain static link would drop (the
//! same class of problem the SYCL crate solves with a DLL).
//!
//! Requires the CUDA Toolkit (`nvcc`) on PATH, or `CUDACXX`/`CUDA_PATH`
//! set. Target GPU architectures come from `RUSTLLAMA_CUDA_ARCHS`
//! (e.g. "80;86;89;90"), defaulting to Ampere→Hopper.

use rustllama_kernels_common::build_support as kc;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = manifest.join("cuda").join("rsl_cuda.cu");
    let inc = manifest.join("include");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", src.display());
    println!(
        "cargo:rerun-if-changed={}",
        inc.join("rsl_cuda.h").display()
    );
    // Blackwell SM12x tensor-core kernels (included by rsl_cuda.cu).
    println!(
        "cargo:rerun-if-changed={}",
        manifest.join("cuda").join("rsl_blackwell.cuh").display()
    );
    // Hopper sm_90a tensor-core kernels (included by rsl_cuda.cu).
    println!(
        "cargo:rerun-if-changed={}",
        manifest.join("cuda").join("rsl_hopper.cuh").display()
    );
    println!("cargo:rerun-if-env-changed=RUSTLLAMA_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDACXX");

    // `iq_grids_cuda.inl` — the IQ codebook tables as `__device__ const` arrays the
    // packed-IQ kernels read on-device, generated from rustllama-gguf's sources (the
    // same tables every backend gets, rustllama-kernels-common) — and `rsl_formats.h`,
    // the device blocks' format codes. Both into OUT_DIR, on every target, so the
    // kernel hash below covers them.
    let iq = kc::IqTables::load(&kc::gguf_src_dir(&manifest));
    let iq_text = iq.write(&kc::IqStyle::CUDA, &out.join("iq_grids_cuda.inl"));
    let fmt_text = kc::write_formats_header(&out);

    // T4: emit RSL_CUDA_KERNEL_HASH on EVERY target (real + macOS stub), before the stub
    // early-return below, so the crate's `KERNEL_HASH` const is always defined and the
    // tuner's `kernel_build_id()` self-heals on a kernel edit — of `cuda/*.cu|cuh`,
    // `include/*.h`, or the generated tables / codes they include.
    let hash = kc::kernel_hash(
        &manifest,
        &[("cuda", &["cu", "cuh"]), ("include", &["h"])],
        &[iq_text.as_bytes(), fmt_text.as_bytes()],
    );
    println!("cargo:rustc-env=RSL_CUDA_KERNEL_HASH={hash}");

    // macOS: there is NO CUDA on Apple. NVIDIA dropped macOS CUDA support
    // around 2019 (last toolkit 10.2 / macOS 10.13) and never shipped it for
    // Apple Silicon, so `nvcc` does not exist on any Mac. Build an inert
    // no-op STATIC stub instead of invoking nvcc: every `rsl_cuda_*` FFI
    // symbol resolves as `long long name(){return 0;}`, so the crate links
    // and rsl_cuda_device_count() returns 0 → the engine sees no NVIDIA
    // device and runs on CPU + (Apple Silicon) the MLX/Metal backend. Gated
    // strictly on TARGET_OS==macos so the real nvcc path on Windows/Linux is
    // byte-for-byte unchanged (this branch is unreachable off macOS). Mirrors
    // the SYCL/MLX stub discipline. Returns early — no nvcc, no iq_grids
    // staging, no cudart/whole-archive/stdc++ link directives.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        build_cuda_stub(&manifest, &out);
        return;
    }

    let windows = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows");
    let nvcc = find_nvcc(windows);

    // gencode flags for the requested SM architectures.
    // Ampere → Hopper by default (Turing sm_75 also fine on CUDA 12/13).
    // Add Blackwell (100;120) via RUSTLLAMA_CUDA_ARCHS on CUDA 12.8+/13.
    let archs = std::env::var("RUSTLLAMA_CUDA_ARCHS").unwrap_or_else(|_| "80;86;89;90".to_string());
    let arch_list: Vec<&str> = archs.split(';').filter(|s| !s.is_empty()).collect();
    let mut cmd = Command::new(&nvcc);
    cmd.arg("-c").arg(&src);
    cmd.arg("-O3").arg("--std=c++17");
    cmd.arg(format!("-I{}", inc.display()));
    // OUT_DIR holds the generated `iq_grids_cuda.inl` the kernel TU includes.
    cmd.arg(format!("-I{}", out.display()));
    for a in &arch_list {
        cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }
    // Blackwell SM12x tensor-core path (rsl_blackwell.cuh). The block-scaled
    // FP4 / FP8 / FP6 / sparse `mma.sync` instructions are ONLY legal on an
    // *architecture-accelerated* target — `sm_120a` / `sm_121a` (the DGX Spark
    // GB10 is sm_121) or the family `sm_12xf` — NOT plain `sm_120`. ptxas
    // rejects them on `.target sm_120`. `arch_major_of` strips the trailing
    // `a`/`f`; when the arch list names an SM12x accelerated target we define
    // `RSL_BLACKWELL_TC` so the real `mma.sync` path compiles; otherwise it
    // stays undefined and the kernels fall back to a scalar body (so the
    // default Ampere→Hopper build, and any plain `sm_120`, compile cleanly).
    // The device code additionally guards on `__CUDA_ARCH__ >= 1200`, so in a
    // mixed list (e.g. "90;121a") the non-Blackwell passes take the fallback.
    let blackwell_tc = arch_list.iter().any(|a| {
        let suffixed = a.ends_with('a') || a.ends_with('f');
        suffixed
            && arch_major_of(a)
                .map(|m| (120..=129).contains(&m))
                .unwrap_or(false)
    });
    if blackwell_tc {
        cmd.arg("-DRSL_BLACKWELL_TC=1");
        // The accelerated mma needs the newer PTX ISA; CUDA 12.8+ supplies it.
        println!("cargo:warning=rustllama-kernels-cuda: Blackwell SM12x tensor-core path ENABLED (RSL_BLACKWELL_TC) for arch list {archs}");
    }
    // Hopper (sm_90a) tensor-core path (rsl_hopper.cuh): `wgmma.mma_async` FP8 +
    // TMA. Like the Blackwell gate, the warpgroup async MMA is only legal on the
    // *architecture-accelerated* `sm_90a` target — ptxas rejects `wgmma` on a
    // plain `.target sm_90`. Define RSL_HOPPER_TC when the arch list names an
    // sm_90x accelerated target; the device code additionally guards on
    // `__CUDA_ARCH__ == 900`, so a mixed list (e.g. "90a;121a") routes the Hopper
    // pass to wgmma and everything else to the scalar fallback. WRITE-BLIND:
    // compile-only here — the project has no Hopper (GH200) to run it on.
    let hopper_tc = arch_list.iter().any(|a| {
        let suffixed = a.ends_with('a') || a.ends_with('f');
        suffixed && arch_major_of(a) == Some(90)
    });
    if hopper_tc {
        cmd.arg("-DRSL_HOPPER_TC=1");
        println!("cargo:warning=rustllama-kernels-cuda: Hopper sm_90a tensor-core path ENABLED (RSL_HOPPER_TC) for arch list {archs}");
    }
    // Also embed PTX for the HIGHEST requested arch. `code=sm_X` bakes in
    // SASS only, which the driver will NOT run on a newer GPU — so a build
    // for sm_80..90 fails on Blackwell (e.g. the GB10 in an NVIDIA DGX
    // Spark) with "no kernel image is available". Adding `code=compute_X`
    // embeds forward-compatible PTX the driver JIT-compiles for any newer
    // architecture (a one-time JIT cost at first load). Set
    // RUSTLLAMA_CUDA_ARCHS to the target's native SM for best perf.
    if let Some(max) = arch_list
        .iter()
        .max_by_key(|a| arch_major_of(a).unwrap_or(0))
    {
        cmd.arg(format!("-gencode=arch=compute_{max},code=compute_{max}"));
    }
    // PIC on Linux; static MSVC CRT-agnostic on Windows (host code is tiny).
    if !windows {
        cmd.arg("--compiler-options").arg("-fPIC");
    }
    let obj = out.join(if windows {
        "rsl_cuda.obj"
    } else {
        "rsl_cuda.o"
    });
    cmd.arg("-o").arg(&obj);

    let status = cmd.status().unwrap_or_else(|e| {
        panic!(
            "rustllama-kernels-cuda: failed to run nvcc ({nvcc:?}): {e}. \
             Install the CUDA Toolkit or set CUDACXX to the nvcc path."
        )
    });
    assert!(status.success(), "nvcc failed to compile {}", src.display());

    // Archive the object into a static lib cargo can link.
    let ar = if windows { "lib" } else { "ar" };
    let lib = out.join(if windows {
        "rsl_cuda.lib"
    } else {
        "librsl_cuda.a"
    });
    let ar_status = if windows {
        Command::new(ar)
            .arg(format!("/OUT:{}", lib.display()))
            .arg(&obj)
            .status()
    } else {
        Command::new(ar).arg("crs").arg(&lib).arg(&obj).status()
    };
    let ok = ar_status.map(|s| s.success()).unwrap_or(false);
    assert!(
        ok,
        "failed to archive rsl_cuda object into {}",
        lib.display()
    );

    println!("cargo:rustc-link-search=native={}", out.display());
    // whole-archive so nvcc's fatbin registration ctors survive the link.
    if windows {
        println!("cargo:rustc-link-arg=/WHOLEARCHIVE:rsl_cuda");
        println!("cargo:rustc-link-lib=static=rsl_cuda");
    } else {
        println!("cargo:rustc-link-arg=-Wl,--whole-archive");
        println!("cargo:rustc-link-lib=static=rsl_cuda");
        println!("cargo:rustc-link-arg=-Wl,--no-whole-archive");
    }

    // Static CUDA runtime + its deps, so only the NVIDIA driver is dynamic.
    if let Some(dir) = cuda_lib_dir() {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    if windows {
        println!("cargo:rustc-link-lib=static=cudart_static");
    } else {
        println!("cargo:rustc-link-lib=static=cudart_static");
        // cudart_static's dependencies on glibc/pthread/rt/dl.
        for l in ["culibos", "pthread", "rt", "dl"] {
            println!("cargo:rustc-link-lib=dylib={l}");
        }
        // nvcc's HOST object references the C++ runtime: `operator
        // new/delete` (the stream ctor uses `new (std::nothrow)`),
        // exception personality (`__gxx_personality_v0`) and static-init
        // guards (`__cxa_guard_*`). Rust links via the C driver (`cc`),
        // which doesn't pull in libstdc++, so link it explicitly.
        // Without this a HEADLESS Linux binary fails at link with
        // undefined C++ symbols — a GUI build only linked because
        // GTK/webkit dragged libstdc++ in transitively. Same on aarch64.
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}

/// macOS: build an inert no-op STATIC archive that resolves every CUDA FFI
/// symbol the Rust crate references, so the crate links without `nvcc`
/// (which does not exist on macOS — NVIDIA dropped Mac CUDA ~2019 and never
/// targeted Apple Silicon). `rsl_cuda_device_count()` returns 0 at runtime →
/// no NVIDIA device → the engine runs on CPU + the MLX/Metal backend. This
/// mirrors the SYCL crate's `build_sycl_stub` and the MLX crate's
/// `build_mlx_stub`.
///
/// The authoritative symbol set is the `extern "C"` block in this crate's
/// `src/lib.rs`. The crate has no `.def`, and the C header lists the packed
/// matvecs through an `RSL_CUDA_DECL_PACKED(...)` macro, so the header can't
/// be scraped literally — the Rust extern declarations are the exact,
/// fully-expanded set of names that must resolve at link. Each is emitted as
/// `long long name(){return 0;}`: empty parens accept any caller ABI, and a 0
/// return is correct for the probes actually called before device_count
/// reports zero (integer/pointer returns); the kernel entry points are never
/// invoked when there is no device and only need to resolve at link time.
///
/// Built as a STATIC archive — compiled with `cc` (clang on macOS) and
/// archived with `ar crs`, the same tools the real nvcc path uses to archive
/// `rsl_cuda.o` — so nothing ships at runtime; the stub links straight into
/// the binary. Unlike the real path it needs NO `--whole-archive` (there are
/// no fatbin registration ctors to preserve), NO `cudart_static`, and NO
/// `libstdc++` (it is plain C).
fn build_cuda_stub(manifest: &std::path::Path, out: &std::path::Path) {
    let lib_rs = manifest.join("src").join("lib.rs");
    println!("cargo:rerun-if-changed={}", lib_rs.display());
    let names = parse_extern_rsl_cuda_fns(&lib_rs);
    assert!(
        !names.is_empty(),
        "rustllama-kernels-cuda build.rs: no `fn rsl_cuda_*` externs parsed from src/lib.rs"
    );

    let mut c = String::with_capacity(16 * 1024);
    c.push_str("/* AUTO-GENERATED by build.rs — no-CUDA stub for macOS.\n");
    c.push_str(" * NVIDIA CUDA does not exist on Apple (nvcc dropped macOS ~2019 and\n");
    c.push_str(" * never targeted Apple Silicon). These no-op symbols satisfy the FFI\n");
    c.push_str(" * so the crate links; rsl_cuda_device_count() returns 0 → no NVIDIA\n");
    c.push_str(" * device → the engine runs on CPU + the MLX/Metal backend. */\n");
    for n in &names {
        c.push_str("long long ");
        c.push_str(n);
        c.push_str("(){return 0;}\n");
    }
    let stub_c = out.join("rsl_cuda_stub.c");
    std::fs::write(&stub_c, &c).expect("write rsl_cuda_stub.c");

    // Compile the no-op TU, then archive it. macOS `cc` is clang and `ar`
    // supports `crs`, matching the Linux/macOS archiving of the real path.
    // `-arch arm64|x86_64` lets a cross-arch build (`cargo build --target
    // {aarch64,x86_64}-apple-darwin`) compile the stub for the requested Mac
    // arch, matching what rustc emits (Rust says `aarch64`, clang says
    // `arm64`; `x86_64` is spelled the same).
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let clang_arch = if target_arch == "aarch64" {
        "arm64"
    } else {
        "x86_64"
    };
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let ar = std::env::var("AR").unwrap_or_else(|_| "ar".to_string());

    let obj = out.join("rsl_cuda_stub.o");
    let status = Command::new(&cc)
        .args(["-O2", "-arch", clang_arch, "-c"])
        .arg(&stub_c)
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| {
            panic!("rustllama-kernels-cuda build.rs: failed to invoke C compiler {cc:?} for the macOS CUDA stub: {e}")
        });
    assert!(
        status.success(),
        "rustllama-kernels-cuda build.rs: {cc} failed to compile the no-op CUDA stub"
    );

    let lib = out.join("librsl_cuda_stub.a");
    // `ar crs` APPENDS to an existing archive, so remove a stale one first to
    // keep incremental rebuilds clean.
    let _ = std::fs::remove_file(&lib);
    let ar_status = Command::new(&ar)
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| {
            panic!("rustllama-kernels-cuda build.rs: failed to invoke {ar:?} to archive the CUDA stub: {e}")
        });
    assert!(
        ar_status.success(),
        "rustllama-kernels-cuda build.rs: {ar} failed to archive the CUDA stub into {}",
        lib.display()
    );

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=rsl_cuda_stub");
}

/// Parse this crate's `extern "C"` FFI block and return every `rsl_cuda_*`
/// function name it declares, in source order. Each declaration line reads
/// `    fn rsl_cuda_NAME(...`; the safe wrappers below the block are named
/// `device_count`/`device_info`/… (no `rsl_` prefix) and *call*, not declare,
/// the externs, so a leading `fn rsl_cuda_` token is an unambiguous filter
/// (a `pub fn` wrapper would trim-start with `pub`, not `fn`). Used only by
/// the macOS stub.
fn parse_extern_rsl_cuda_fns(lib_rs: &std::path::Path) -> Vec<String> {
    let text = std::fs::read_to_string(lib_rs)
        .unwrap_or_else(|e| panic!("rustllama-kernels-cuda build.rs: read {lib_rs:?}: {e}"));
    let mut names = Vec::new();
    for line in text.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("fn rsl_cuda_") {
            // `rest` = "NAME(...) -> ...;" → take up to the first char that
            // can't be part of a Rust identifier.
            let end = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            if end > 0 {
                names.push(format!("rsl_cuda_{}", &rest[..end]));
            }
        }
    }
    names
}

/// Parse the numeric SM major from an arch token, tolerating the
/// architecture-accelerated (`a`) and family (`f`) suffixes: `"90"`→90,
/// `"120a"`→120, `"121f"`→121. `None` when the token has no leading digits.
/// Used both to pick the highest arch for the forward-compat PTX line and to
/// detect an SM12x accelerated target for the Blackwell tensor-core gate.
fn arch_major_of(a: &str) -> Option<u32> {
    let digits: String = a.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().ok()
}

/// Resolve the `nvcc` compiler. `CUDACXX` wins; otherwise prefer the
/// `bin/nvcc` under `CUDA_PATH`/`CUDA_HOME`/`/usr/local/cuda` (robust when
/// the toolkit's `bin` isn't on the build subprocess's PATH yet — e.g. a
/// fresh `winget install Nvidia.CUDA` before a shell restart); finally
/// fall back to a bare `nvcc` on PATH.
fn find_nvcc(windows: bool) -> String {
    if let Ok(cc) = std::env::var("CUDACXX") {
        return cc;
    }
    let exe = if windows { "nvcc.exe" } else { "nvcc" };
    let roots = std::env::var("CUDA_PATH")
        .into_iter()
        .chain(std::env::var("CUDA_HOME"))
        .map(PathBuf::from)
        .chain(std::iter::once(PathBuf::from("/usr/local/cuda")));
    for root in roots {
        let p = root.join("bin").join(exe);
        if p.exists() {
            return p.to_string_lossy().into_owned();
        }
    }
    "nvcc".to_string()
}

/// Best-effort CUDA `lib`/`lib64` directory from `CUDA_PATH`/`CUDA_HOME`
/// or the conventional install location.
fn cuda_lib_dir() -> Option<PathBuf> {
    let root = std::env::var("CUDA_PATH")
        .or_else(|_| std::env::var("CUDA_HOME"))
        .map(PathBuf::from)
        .ok()
        .or_else(|| {
            let d = PathBuf::from("/usr/local/cuda");
            d.exists().then_some(d)
        })?;
    for sub in ["lib64", "lib/x64", "lib"] {
        let p = root.join(sub);
        if p.exists() {
            return Some(p);
        }
    }
    None
}
