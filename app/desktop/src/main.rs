//! rustllama dispatcher.
//!
//! Parses argv and routes:
//!   - `rustllama gui` → the native egui GUI (feature `gui` required)
//!   - everything else → `rustllama_cli::run`
//!
//! When the `gui` feature is built, the GUI subcommand starts its built-in
//! server in-process (`rustllama_cli::start_builtin_server`) before the
//! egui window opens — unless a rustllama server is already running here
//! or `--base-url` / `[ui].server_url` names another server
//! (`rustllama_cli::resolve_chat_target`, shared with `chat`).

use clap::Parser;
use rustllama_cli::{Cli, Command};

fn main() -> anyhow::Result<()> {
    // Autodetect + register GPU-runtime DLL dirs BEFORE any SYCL symbol
    // is touched (the kernel DLL is delay-loaded, so this in-process
    // PATH prepend takes effect when it binds). Makes `serve`/`gui`
    // work from a bare shell without run-sycl.bat. No-op off-Windows.
    rustllama_runtime::ensure_gpu_dll_search_paths();
    // Silence the oneAPI Unified Runtime loader's benign adapter-init banner on
    // non-Intel hosts. On an NVIDIA-only / CPU box the bundled Level-Zero
    // adapter fails a version check against an absent/old L0 driver and the UR
    // loader logs `UR adapter initialization failed: 43 (UNSUPPORTED_VERSION)`
    // — confusing but harmless (the CUDA/CPU path is unaffected). Lower the UR
    // loader + L0-adapter log components to `quiet` (the documented
    // `UR_LOG_<component>=level:<lvl>` knobs); this only changes logging, never
    // device selection, so it's inert on Intel hosts. Set BEFORE any SYCL symbol
    // binds (the kernel lib is delay-loaded) so the loader reads it at init, and
    // leave a user-provided value alone for debugging.
    if std::env::var_os("UR_LOG_LOADER").is_none() {
        std::env::set_var("UR_LOG_LOADER", "level:quiet");
    }
    if std::env::var_os("UR_LOG_LEVEL_ZERO").is_none() {
        std::env::set_var("UR_LOG_LEVEL_ZERO", "level:quiet");
    }
    let cli = Cli::parse();

    match cli.command {
        Command::Gui {
            base_url,
            ip,
            port,
            api_key,
        } => {
            #[cfg(feature = "gui")]
            {
                // `run_gui` owns the calling thread for the lifetime of
                // the egui window (eframe drives the event loop); the
                // embedded server runs on a dedicated tokio runtime
                // spawned on a worker thread. We don't return from
                // `run_ui` until the window closes.
                let config_path = cli
                    .config
                    .clone()
                    .or_else(rustllama_config::default_config_path)
                    .ok_or_else(|| anyhow::anyhow!("cannot resolve config path"))?;
                let target = rustllama_cli::resolve_chat_target(
                    &config_path,
                    base_url,
                    ip,
                    port,
                    api_key,
                    cli.profile.clone(),
                );
                return run_gui(target);
            }
            #[cfg(not(feature = "gui"))]
            {
                let _ = (base_url, ip, port, api_key);
                anyhow::bail!(
                    "this binary was built without the `gui` feature; \
                     rebuild with `cargo build --release --features gui`"
                );
            }
        }
        _ => {
            // Non-GUI commands route through `rustllama-cli`, which is
            // async itself — spin up a multi-thread tokio runtime here
            // since the binary isn't `#[tokio::main]` (the gui arm needs
            // to own the main thread when the gui feature is on).
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(rustllama_cli::run(cli))
        }
    }
}

#[cfg(feature = "gui")]
fn run_gui(target: rustllama_cli::ChatTarget) -> anyhow::Result<()> {
    use tracing_subscriber::fmt::writer::MakeWriterExt;

    // GUI processes have no console attached when launched from File
    // Explorer / Start menu, so stderr-only tracing is invisible.
    // Mirror logs into `<cache_dir>/gui.log` (rotating-append) so any
    // crash leaves a forensic trail the user can share. Errors here
    // fall back to a no-op writer — better to lose logs than to
    // refuse to launch.
    let log_path = rustllama_runtime::paths().cache_dir.join("gui.log");
    let _ = std::fs::create_dir_all(&rustllama_runtime::paths().cache_dir);
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .ok();
    if let Some(f) = log_file {
        let writer = std::sync::Mutex::new(f).with_max_level(tracing::Level::INFO);
        tracing_subscriber::fmt()
            .with_writer(writer)
            .with_ansi(false)
            .try_init()
            .ok();
    } else {
        tracing_subscriber::fmt::try_init().ok();
    }

    // Install the crash-log panic hook so any panic on either the
    // main GUI thread OR the embedded server worker thread writes
    // a structured crash report to `<cache_dir>/crashes/<ts>.json`.
    // `set_hook` is process-wide, so calling once here covers all
    // future threads including the one we spawn below.
    rustllama_runtime::crash::install_panic_hook(env!("CARGO_PKG_VERSION"), "gui");

    tracing::info!(
        log_path = %log_path.display(),
        "rustllama GUI starting"
    );

    // Startup SYCL probe — runs unconditionally so the user can see
    // device-visibility status in `gui.log` without needing to
    // trigger a chat first. Shows up immediately after the
    // "rustllama GUI starting" line.
    match rustllama_kernels_sycl::device_count() {
        Ok(n) if n > 0 => {
            // Best-effort device-info dump for the first visible device.
            let info = rustllama_kernels_sycl::device_info(0).ok();
            tracing::info!(
                device_count = n,
                device_0_name = info.as_ref().map(|i| i.name.as_str()).unwrap_or("?"),
                device_0_driver = info
                    .as_ref()
                    .map(|i| i.driver_version.as_str())
                    .unwrap_or("?"),
                device_0_vendor_id = info
                    .as_ref()
                    .map(|i| format!("0x{:04X}", i.vendor_id))
                    .unwrap_or_default(),
                device_0_vram_mb = info
                    .as_ref()
                    .map(|i| i.vram_bytes / (1024 * 1024))
                    .unwrap_or(0),
                "SYCL device(s) detected — generation will dispatch to the GPU"
            );
        }
        Ok(_) => {
            tracing::warn!(
                "SYCL backend compiled in but `device_count() == 0` — \
                 no Intel GPU visible. Generation will use the CPU path. \
                 Check that the Intel graphics driver + oneAPI Level Zero \
                 loader are installed."
            );
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                "SYCL device probe failed — generation will use the CPU path"
            );
        }
    }

    // The server (`resolve_chat_target`): `--base-url` / `--ip` / `--port` or
    // `[ui].server_url`, else the built-in one — a rustllama server already running here
    // (attached as a client: one model in memory, not two), else one started now on its
    // own thread, BEFORE the window opens so the GUI's first health poll finds it. It
    // lives until the process exits (the window closing).
    tracing::info!(
        url = %target.url,
        builtin = target.builtin,
        start = target.start_builtin,
        "GUI server target"
    );
    if target.start_builtin {
        // Started GUI-embedded: its first-load autotune runs as a subprocess behind a
        // progress modal instead of blocking the start. A start that fails is logged
        // (gui.log) and the GUI shows the server as offline.
        let _server = rustllama_cli::start_builtin_server(
            target.config_path.clone(),
            target.profile.clone(),
            true,
        )?;
    }

    // Native egui GUI, driving the server over HTTP via rustllama-client.
    rustllama_gui::run_ui(target.url, target.api_key)?;

    tracing::info!("rustllama GUI exiting cleanly");
    Ok(())
}
