@echo off
title SpeakEase AI Launcher
color 0B
echo ===================================================
echo   SpeakEase AI - Launching Backend and Frontend
echo ===================================================
echo.

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PYTHON=%ROOT%\.venv\Scripts\python.exe"
set "FRONTEND=%ROOT%\frontend"

if not exist "%PYTHON%" (
    echo [ERROR] Python virtual environment not found at:
    echo   %PYTHON%
    echo Please create .venv and install requirements.txt first.
    pause
    exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js / npm is not installed or not in PATH.
    echo Please install Node.js LTS from https://nodejs.org/
    pause
    exit /b 1
)

if not exist "%FRONTEND%\node_modules\.bin\vite.cmd" (
    echo [INFO] Installing frontend packages for the first time...
    pushd "%FRONTEND%"
    call npm install --no-audit --no-fund
    if errorlevel 1 (
        echo [ERROR] npm install failed. Check your internet connection and retry.
        popd
        pause
        exit /b 1
    )
    popd
    echo.
)

echo [1/3] Starting FastAPI backend on http://127.0.0.1:8000 ...
echo       (No --reload so LSTM + T5-Small load faster and use less RAM)
start "SpeakEase AI - Backend (FastAPI)" /D "%ROOT%" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

echo [2/3] Starting React/Vite frontend on http://localhost:5173 ...
start "SpeakEase AI - Frontend (React)" /D "%FRONTEND%" cmd /k "npm run dev"

echo [3/3] Waiting for AI models (LSTM + T5-Small) to finish loading...
echo       This usually takes 15-45 seconds on first launch.
set "READY=0"
for /L %%I in (1,1,90) do (
    curl.exe -fsS --max-time 2 http://127.0.0.1:8000/health >nul 2>&1
    if not errorlevel 1 (
        set "READY=1"
        goto :open_browser
    )
    timeout /t 1 /nobreak >nul
)

:open_browser
if "%READY%"=="1" (
    echo       [OK] Backend API and AI models are online!
) else (
    echo       [WARN] Backend is still loading. Opening browser anyway;
    echo              the page will auto-connect as soon as models finish loading.
)
start "" "http://localhost:5173"

echo.
echo ===================================================
echo   SpeakEase AI is running!
echo   - Frontend : http://localhost:5173
echo   - API Docs : http://127.0.0.1:8000/docs
echo   - Health   : http://127.0.0.1:8000/health
echo.
echo   To stop: close the Backend and Frontend windows.
echo ===================================================
echo.
pause
