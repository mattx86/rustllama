@echo off
REM ===========================================================================
REM Build the Linux x86_64 GUI (native egui) release artifact inside the Rocky
REM Linux 10 GPU image (Intel oneAPI icx + CUDA nvcc), then package it self-
REM contained: release\rustllama-<ver>-linux-x86_64.tar.gz. The single binary is
REM a superset (GUI + CLI + server, all backends compiled in) + the bundled
REM oneAPI SYCL runtime .so's; the egui GL/X11 libs are host-provided.
REM The images, volumes and mounts are scripts\_docker_linux.bat's.
REM ===========================================================================
call "%~dp0_docker_linux.bat" x86_64 bash scripts/_release_build_linux.sh x86_64
exit /b %ERRORLEVEL%
