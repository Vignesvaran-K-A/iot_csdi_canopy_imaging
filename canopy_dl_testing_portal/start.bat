@echo off
title Canopy DL Testing Studio
echo ========================================================
echo   Launching Canopy DL Testing Studio (Port 8001)
echo ========================================================
if exist "D:\envs\instance_seg\python.exe" (
    "D:\envs\instance_seg\python.exe" run_portal.py
) else (
    python run_portal.py
)
pause
