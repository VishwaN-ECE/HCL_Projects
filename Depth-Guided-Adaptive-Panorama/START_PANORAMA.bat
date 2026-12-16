@echo off
setlocal
cd /d "%~dp0"
title Depth AI Panorama Studio
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating Python environment...
  py -3.10 -m venv .venv
  if errorlevel 1 py -3 -m venv .venv
  if errorlevel 1 (
    echo Could not create the Python environment. Install Python 3.10 or newer and enable Add Python to PATH.
    pause
    exit /b 1
  )
)
echo [2/3] Checking/installing required packages. This can take several minutes on first launch.
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Package installation failed. Check internet connection and the error above.
  pause
  exit /b 1
)
echo [3/3] Starting Panorama Studio...
start "Panorama Studio Browser" http://127.0.0.1:5000
".venv\Scripts\python.exe" web_app.py
pause
