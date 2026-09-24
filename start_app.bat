@echo off
title PneumoDetect AI - Starting...
color 0B

echo.
echo ======================================================================
echo   PneumoDetect AI - Multi-Modal Pneumonia Screening System
echo   Starting server, please wait...
echo ======================================================================
echo.

:: Kill any existing process on port 5000
for /f "tokens=5" %%a in ('netstat -aon ^| findstr :5000 ^| findstr LISTENING 2^>nul') do (
    taskkill /PID %%a /F >nul 2>&1
)

:: Wait a moment for port to be freed
timeout /t 2 /nobreak >nul

echo [OK] Port 5000 cleared.
echo [..] Loading AI models (this may take 10-20 seconds)...
echo.

:: Start the Flask server in background
start "PneumoDetect Server" /B .venv\Scripts\python.exe app.py

:: Wait for server to start
timeout /t 12 /nobreak >nul

:: Open browser
echo [OK] Server started! Opening browser...
start http://127.0.0.1:5000

echo.
echo ======================================================================
echo   App is running at: http://127.0.0.1:5000
echo   Close this window ONLY when done using the app.
echo ======================================================================
echo.
echo Press any key to open the app again in browser...
pause >nul
start http://127.0.0.1:5000
