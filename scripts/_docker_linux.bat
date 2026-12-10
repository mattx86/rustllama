@echo off
setlocal ENABLEEXTENSIONS
REM Shared Docker launcher behind the Linux build / test / release wrappers:
REM
REM   _docker_linux.bat <x86_64|aarch64|cpu> <command...>
REM
REM builds the image for that target (Docker's layer cache makes this fast when
REM the Dockerfiles are unchanged; skipping an existing image had left a stale
REM base after a Dockerfile change) and runs <command...> in it with the repo at
REM /work. The Linux target dir and crate registry live in named volumes, one
REM pair per image, so they never mix with the Windows target\ or each other.
REM
REM   x86_64   Rocky Linux 10 + Intel oneAPI icx + CUDA nvcc
REM            (Dockerfile.linux, then Dockerfile.linux-gpu on top of it)
REM   aarch64  Ubuntu 24.04 aarch64 + CUDA-for-ARM (Dockerfile.linux-arm64-gpu;
REM            SYCL is x86-only, so kernels-sycl builds its no-op stub). On an
REM            x86 host this runs under buildx + QEMU emulation: SLOW.
REM   cpu      the plain Rocky Linux 10 image (no GPU toolchains), the source
REM            mounted read-only: enough for the toolchain-free crates only.
REM
REM Compiling here validates the build; running the GPU backends needs the
REM physical GPU + driver, which a container on a non-GPU host does not have.

REM `shift` moves %0 too: take this script's dir and name before it.
set "HERE=%~dp0"
set "ME=%~nx0"
set "TGT=%~1"
if "%TGT%"=="" goto usage
shift
set "RUN="
:collect
if "%~1"=="" goto collected
set "RUN=%RUN% %1"
shift
goto collect
:collected
if "%RUN%"=="" goto usage

set "BASE=rustllama-build-linux"
for %%I in ("%HERE%..") do set "REPO=%%~fI"

if /I "%TGT%"=="x86_64" goto x86_64
if /I "%TGT%"=="aarch64" goto aarch64
if /I "%TGT%"=="cpu" goto cpu
goto usage

:x86_64
call :base
if errorlevel 1 exit /b 1
set "IMG=rustllama-build-gpu"
echo ^>^> building GPU image (%IMG%: + CUDA nvcc + Intel oneAPI icx)...
docker build -t %IMG% -f "%HERE%Dockerfile.linux-gpu" "%HERE%."
if errorlevel 1 ( echo ERROR: GPU image build failed & exit /b 1 )
echo ^>^> running in %IMG%:%RUN%
docker run --rm ^
  -v "%REPO%:/work" ^
  -v rustllama_gpu_target:/target ^
  -v rustllama_cargo_reg:/usr/local/cargo/registry ^
  -e CARGO_TARGET_DIR=/target ^
  -w /work ^
  %IMG% %RUN%
exit /b %ERRORLEVEL%

:aarch64
set "IMG=rustllama-build-arm64-gpu"
echo ^>^> ensuring QEMU binfmt for cross-arch emulation (no-op on native ARM)...
docker run --rm --privileged tonistiigi/binfmt --install arm64 >nul 2>&1
echo ^>^> building ARM64 GPU image (%IMG%: Ubuntu 24.04 aarch64 + CUDA-for-ARM)...
docker buildx build --platform linux/arm64 -t %IMG% -f "%HERE%Dockerfile.linux-arm64-gpu" --load "%HERE%."
if errorlevel 1 ( echo ERROR: ARM64 GPU image build failed & exit /b 1 )
echo ^>^> running in %IMG% (aarch64):%RUN%
docker run --rm --platform linux/arm64 ^
  -v "%REPO%:/work" ^
  -v rustllama_arm64_target:/target ^
  -v rustllama_arm64_cargo_reg:/usr/local/cargo/registry ^
  -e CARGO_TARGET_DIR=/target ^
  -w /work ^
  %IMG% %RUN%
exit /b %ERRORLEVEL%

:cpu
call :base
if errorlevel 1 exit /b 1
echo ^>^> running in %BASE%:%RUN%
docker run --rm ^
  -v "%REPO%:/work:ro" ^
  -v rustllama_rocky10_target:/target ^
  -v rustllama_cargo_reg:/usr/local/cargo/registry ^
  -e CARGO_TARGET_DIR=/target ^
  -w /work ^
  %BASE% %RUN%
exit /b %ERRORLEVEL%

:base
echo ^>^> building base Rocky 10 image (%BASE%; egui/GL deps + patchelf)...
docker build -t %BASE% -f "%HERE%Dockerfile.linux" "%HERE%."
if errorlevel 1 ( echo ERROR: base image build failed & exit /b 1 )
exit /b 0

:usage
echo usage: %ME% ^<x86_64^|aarch64^|cpu^> ^<command...^>
exit /b 2
