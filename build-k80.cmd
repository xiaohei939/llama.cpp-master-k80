@echo off
rem Wrapper so the build works even when the PowerShell execution policy forbids running .ps1 files.
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-k80.ps1" %*
exit /b %ERRORLEVEL%
