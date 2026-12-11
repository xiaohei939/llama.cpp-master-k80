@echo off
rem Persistent OpenAI-compatible API server: 2x Tesla K80 layer split, 27B Q4_0,
rem 32K context, MTP speculative decoding. Measured 6.3 tok/s decode on this box.
rem Usage: serve-k80.cmd [-Ctx 32768] [-Ubatch 256] [-Port 8080] [-NoSpec] [-NoVision] [-DryRun]
rem NOTE: keep this file ASCII-only; cmd.exe mangles non-ASCII in batch files.
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve-k80.ps1" %*
exit /b %ERRORLEVEL%
