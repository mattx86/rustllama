@echo off
REM ===========================================================================
REM Build the Linux aarch64 (ARMv9) GUI (native egui) release artifact for
REM NVIDIA Grace / DGX Spark, inside the Ubuntu 24.04 aarch64 + CUDA-for-ARM
REM image, then package it self-contained:
REM   release\rustllama-<ver>-linux-aarch64.tar.gz
REM The single binary is a superset (GUI + CLI + server) and still runs headless
REM via `rustllama serve` on a display-less box. CUDA + CPU/NEON; SYCL is x86-only
REM -> no-op stub, no bundled oneAPI libs. (HEADLESS=1 would build server-only.)
REM
REM On an x86 host this cross-builds via buildx + QEMU (SLOW: the whole
REM workspace compiles under emulation). On a native ARM host it runs natively.
REM The images, volumes and mounts are scripts\_docker_linux.bat's.
REM ===========================================================================
call "%~dp0_docker_linux.bat" aarch64 bash scripts/_release_build_linux.sh aarch64
exit /b %ERRORLEVEL%
