@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment is missing. Follow setup instructions in README.md.
    pause
    exit /b 1
)
echo Starting Pulse dashboard at http://127.0.0.1:5000
echo Keep this window open while using the dashboard.
".venv\Scripts\python.exe" app.py
if errorlevel 1 (
    echo.
    echo The dashboard could not start. See the error above.
    pause
)
endlocal
