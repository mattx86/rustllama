@echo off
REM Fast Linux test of the toolchain-free crates inside the plain Rocky Linux 10
REM image (no GPU toolchains), from Windows via Docker Desktop. The same crates
REM and test targets as CI's cargo-check job (.github/workflows/ci.yml,
REM FREE_CRATES): the ones with NO Intel-oneAPI / CUDA-toolkit dependency, so
REM they build without icx/nvcc. Extra arguments go to cargo test.
REM
REM   scripts\build-linux-docker.bat
REM
REM This is NOT a full build: because the compute kernels are real-only, the
REM GPU-dependent crates (models, engine, server, cli, app) require Intel oneAPI
REM (icx/icpx) + the CUDA Toolkit (nvcc). For a full Linux build or test use
REM scripts\build-linux-gpu-docker.bat (the GPU image has both).
REM The image, volumes and mounts are scripts\_docker_linux.bat's.
call "%~dp0_docker_linux.bat" cpu cargo test --tests --lib ^
    -p rustllama-config -p rustllama-tensor -p rustllama-tokenizer ^
    -p rustllama-gguf -p rustllama-kernels-cpu -p rustllama-l0-sys ^
    -p rustllama-runtime -p rustllama-hub -p rustllama-npu ^
    -p rustllama-kernels-common %*
exit /b %ERRORLEVEL%
