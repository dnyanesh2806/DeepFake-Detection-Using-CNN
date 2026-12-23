@echo off
cd /d "%~dp0"
title DeepFake Detection App

echo Starting DeepFake Detection Demo...
echo Keep this window open while using the app in your browser.
echo Press Ctrl+C to stop the server.
echo.

set "PYTHONIOENCODING=utf-8"

if exist "C:\Python314\python.exe" (
    "C:\Python314\python.exe" app.py
) else (
    python app.py
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo App exited with an error.
    pause
)
