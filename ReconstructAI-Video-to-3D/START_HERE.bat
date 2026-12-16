@echo off
setlocal
cd /d "%~dp0"
title ReconstructAI - Persistent Launcher
REM /k deliberately keeps the terminal open even if startup fails.
cmd.exe /k ""%~dp0run_local_windows.bat""
