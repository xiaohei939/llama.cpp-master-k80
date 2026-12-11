@echo off
rem Qwen2.5-Coder-7B-Q4_0 on one Tesla K80 (single GPU, fastest). Port 8081.
rem Usage: serve-7b.cmd [-Ctx 32768] [-Port 8081] [-MainGpu 1]
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve-7b.ps1" %*
exit /b %ERRORLEVEL%
