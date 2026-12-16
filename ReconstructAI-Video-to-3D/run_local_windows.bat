@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title ReconstructAI - Server
if not exist logs mkdir logs
set "LOG=%CD%\logs\startup.log"
set "PYTHONUNBUFFERED=1"

call :banner
>"%LOG%" echo ReconstructAI startup - %DATE% %TIME%
>>"%LOG%" echo Project: %CD%

REM Locate Python without asking the user for any paths.
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if not defined PY (
  where py >nul 2>&1
  if not errorlevel 1 (
    echo [1/5] Creating Python environment...
    py -3 -m venv .venv >>"%LOG%" 2>&1
    if not errorlevel 1 set "PY=%CD%\.venv\Scripts\python.exe"
  )
)
if not defined PY (
  where python >nul 2>&1
  if not errorlevel 1 (
    echo [1/5] Creating Python environment with python...
    python -m venv .venv >>"%LOG%" 2>&1
    if not errorlevel 1 set "PY=%CD%\.venv\Scripts\python.exe"
  )
)
if not defined PY goto :python_error
if not exist "%PY%" goto :python_error

"%PY%" --version
>>"%LOG%" "%PY%" --version

echo [2/5] Checking dependencies...
"%PY%" -c "import fastapi,uvicorn,cv2,numpy,multipart,open3d" >>"%LOG%" 2>&1
if errorlevel 1 (
  echo Installing required Python packages. This is normally needed only once...
  "%PY%" -m pip install --disable-pip-version-check -r requirements.txt >>"%LOG%" 2>&1
  if errorlevel 1 goto :dependency_error
)
"%PY%" -c "import fastapi,uvicorn,cv2,numpy,multipart,open3d; print('Dependencies OK')" || goto :dependency_error

echo [3/5] Detecting COLMAP automatically...
"%PY%" engine\colmap_locator.py >"%TEMP%\reconstructai_colmap.txt" 2>>"%LOG%"
if not errorlevel 1 (
  set /p COLMAP_EXE=<"%TEMP%\reconstructai_colmap.txt"
  echo [OK] COLMAP detected.
  >>"%LOG%" echo COLMAP detected: %COLMAP_EXE%
) else (
  echo [WARNING] COLMAP was not found. The website can open, but reconstruction will need COLMAP installed.
  >>"%LOG%" echo WARNING: COLMAP not detected
)

echo [4/5] Checking port 8000...
netstat -ano | findstr ":8000" | findstr "LISTENING" >nul
if not errorlevel 1 (
  echo [ERROR] Port 8000 is already in use. Another server may already be running.
  echo Try opening http://127.0.0.1:8000 before starting another copy.
  >>"%LOG%" echo ERROR: Port 8000 already in use
  goto :finish_error
)

echo [5/5] Starting web server...
echo.
echo Website: http://127.0.0.1:8000
echo Keep this window open while using ReconstructAI.
echo Press CTRL+C to stop the server.
echo.
>>"%LOG%" echo Starting Uvicorn - %DATE% %TIME%
start "" http://127.0.0.1:8000
"%PY%" -u -m uvicorn app:app --host 127.0.0.1 --port 8000 --log-level info >>"%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
echo.
echo [SERVER STOPPED] Exit code: %RC%
echo Full error details: %LOG%
echo.
type "%LOG%"
goto :finish_error

:python_error
echo [ERROR] Python 3.10 or newer was not found, or the virtual environment could not be created.
echo Install Python 3.12 with the Python Launcher enabled, then run START_HERE.bat again.
>>"%LOG%" echo ERROR: Python unavailable or venv creation failed
goto :finish_error

:dependency_error
echo [ERROR] Python dependency installation or import failed.
echo See: %LOG%
>>"%LOG%" echo ERROR: dependency installation/import failed
goto :finish_error

:finish_error
echo.
echo ReconstructAI has stopped. This window will remain open.
echo Log file: %LOG%
echo Press any key to close this window.
pause >nul
exit /b 1

:banner
echo ============================================================
echo ReconstructAI - Automatic Video-to-3D Platform
echo Project: %CD%
echo ============================================================
exit /b 0
