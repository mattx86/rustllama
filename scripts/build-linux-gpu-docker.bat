@echo off
REM Build / test rustllama for Linux x86_64 with BOTH GPU backends (Intel SYCL +
REM NVIDIA CUDA, always compiled in) inside the Rocky Linux 10 GPU image (CUDA
REM nvcc + Intel oneAPI icx), from Windows. Passes its arguments straight to
REM scripts/build.sh, e.g.:
REM
REM   scripts\build-linux-gpu-docker.bat              GUI (native egui) + CLI + server
REM   scripts\build-linux-gpu-docker.bat --headless   server-only
REM   scripts\build-linux-gpu-docker.bat test         the test suites
REM
REM The images, volumes and mounts are scripts\_docker_linux.bat's.
call "%~dp0_docker_linux.bat" x86_64 bash scripts/build.sh %*
exit /b %ERRORLEVEL%
