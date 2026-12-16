@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist logs mkdir logs
set "LOG=%CD%\logs\diagnostics.txt"
>"%LOG%" echo ReconstructAI diagnostics - %DATE% %TIME%
echo Running diagnostics. Results: %LOG%
echo.
where py >>"%LOG%" 2>&1
where python >>"%LOG%" 2>&1
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" --version >>"%LOG%" 2>&1
  ".venv\Scripts\python.exe" -c "import fastapi,uvicorn,cv2,numpy,multipart; print('Dependencies OK'); print('OpenCV',cv2.__version__); print('NumPy',numpy.__version__)" >>"%LOG%" 2>&1
  ".venv\Scripts\python.exe" engine\colmap_locator.py >>"%LOG%" 2>&1
  ".venv\Scripts\python.exe" -c "import app; print('App import OK'); print(app.health())" >>"%LOG%" 2>&1
) else (
  echo .venv Python not found >>"%LOG%"
)
netstat -ano | findstr ":8000" >>"%LOG%" 2>&1
echo.
type "%LOG%"
echo.
pause
