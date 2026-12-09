//! Binary-crate build script: per-platform link setup for the SYCL
//! kernel DLL/.so. Runs on every build (the kernels are real-only and
//! always linked); there is no frontend codegen step.

fn main() {
    // The SYCL kernels are ALWAYS linked (the kernels-sycl crate is
    // real-only), so this per-platform link setup is unconditional.
    // `rustc-link-arg` from THIS (the binary) crate reaches the final
    // link; the same arg from the kernels-sycl dep would NOT.
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "windows" {
        // Delay-load the SYCL kernel DLL so its transitive oneAPI
        // dependencies (sycl*.dll, ur_loader, libhwloc-15, …) are NOT
        // bound at process init. That lets `main()` prepend the
        // autodetected oneAPI dirs to PATH before the first `rsl_*` call
        // (see rustllama_runtime::ensure_gpu_dll_search_paths), which is
        // what makes a bare-shell launch work without run-sycl.bat.
        // delayimp.lib provides the delay-load thunk resolver; found via
        // the MSVC LIB path (build-env.bat sources vcvarsall).
        println!("cargo:rustc-link-arg=delayimp.lib");
        println!("cargo:rustc-link-arg=/DELAYLOAD:rsl_kernels.dll");
    } else if target_os == "macos" {
        // The SYCL stub (librsl_kernels.dylib) and the Metal shim
        // (librsl_mlx.dylib) are copied beside the binary with @rpath install
        // names; dyld spells "the binary's own directory" `@loader_path`
        // (`$ORIGIN` is ELF-only: dyld takes it literally and fails to start).
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
    } else {
        // On Linux the SYCL kernels live in librsl_kernels.so, which the
        // kernels-sycl build script copies next to the produced binary.
        // Add an `$ORIGIN` rpath so the dynamic loader finds it beside the
        // executable (ship the .so alongside the binary).
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
}
