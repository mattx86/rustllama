@echo off
setlocal ENABLEEXTENSIONS
REM Build rustllama for ARM64 / ARMv9 Linux with the NVIDIA CUDA backend
REM (NVIDIA Grace / DGX Spark, GB10) inside the Ubuntu 24.04 aarch64 +
REM CUDA-for-ARM image. NO Intel oneAPI: SYCL is x86_64-only, so kernels-sycl
REM builds a no-op stub and the binary runs on CPU (NEON) + native CUDA.
REM Passes its arguments to scripts/build.sh:
REM
REM   scripts\build-linux-arm64-gpu-docker.bat         headless (server)
REM   scripts\build-linux-arm64-gpu-docker.bat --gui   + native egui GUI
REM
REM Headless by default (unlike build.sh): the Spark is a server / dev target,
REM and on an x86 host the whole workspace compiles under QEMU emulation, where
REM the GUI's crates are a long extra wait. The images, volumes and mounts are
REM scripts\_docker_linux.bat's.
set "ARGS=%*"
if "%ARGS%"=="" set "ARGS=--headless"
call "%~dp0_docker_linux.bat" aarch64 bash scripts/build.sh %ARGS%
exit /b %ERRORLEVEL%
