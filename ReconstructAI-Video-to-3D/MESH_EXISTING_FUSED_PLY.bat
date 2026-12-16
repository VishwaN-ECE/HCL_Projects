@echo off
setlocal
cd /d "%~dp0"
title ReconstructAI - Mesh Existing Fused Point Cloud
if not exist ".venv\Scripts\python.exe" (
  echo Creating the project Python environment...
  py -3 -m venv .venv
  if errorlevel 1 (echo [ERROR] Could not create Python environment. Install Python 3.12 with the Python Launcher. & pause & exit /b 1)
)
echo.
echo Paste the full path to your existing fused.ply file.
echo Example: C:\Users\VISHWA\AppData\Local\ReconstructAI\jobs\JOB_ID\workspace\dense\fused.ply
set /p INPUT=Fused PLY path: 
set "INPUT=%INPUT:"=%"
if not exist "%INPUT%" (echo [ERROR] File not found: %INPUT% & pause & exit /b 1)
echo.
echo Creating a Poisson surface mesh from the existing point cloud...
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (echo [ERROR] Dependency installation failed. See above. & pause & exit /b 1)
.venv\Scripts\python.exe engine\mesh_existing.py --input "%INPUT%"
if errorlevel 1 (echo. & echo [ERROR] Meshing failed. See poisson_meshing.log beside fused.ply. & pause & exit /b 1)
echo.
echo Open reconstructed_mesh_poisson.ply in MeshLab.
pause
