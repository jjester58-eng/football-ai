@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv-architecture\Scripts\python.exe" (
    echo Creating the Architecture Studio Python environment...
    py -3.11 -m venv .venv-architecture
    if errorlevel 1 (
        echo Could not create the environment. Install Python 3.11 first.
        pause
        exit /b 1
    )
)

echo Installing or updating the small local companion requirements...
".venv-architecture\Scripts\python.exe" -m pip install --upgrade pip
".venv-architecture\Scripts\python.exe" -m pip install -r architecture_companion\requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    pause
    exit /b 1
)

echo.
echo Starting Architecture Studio at http://127.0.0.1:8765
echo Keep this window open while using the local companion.
start "" http://127.0.0.1:8765
".venv-architecture\Scripts\python.exe" -m uvicorn architecture_companion.main:app --host 127.0.0.1 --port 8765
pause
