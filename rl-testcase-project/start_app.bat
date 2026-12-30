@echo off
title RL TestGen Workbench Launcher
cd /d "%~dp0"

echo [1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "RL TestGen Backend (8000)" cmd /k "cd /d "%~dp0" && python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

timeout /t 2 /nobreak >nul

echo [2/2] Starting Vite Frontend on http://127.0.0.1:5173 ...
start "RL TestGen Frontend (5173)" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo Backend API:  http://127.0.0.1:8000/docs
echo Frontend IDE: http://127.0.0.1:5173
echo.
pause
