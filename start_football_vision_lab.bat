@echo off
setlocal
cd /d "%~dp0"
echo.
echo ============================================
echo       FOOTBALL VISION LAB - LOCAL PC
echo ============================================
echo Keep this window open while using the Lab.
if not exist ".venv-football-vision\Scripts\python.exe" (
  echo Creating Python 3.11 environment...
  py -3.11 -m venv .venv-football-vision
  if errorlevel 1 (
    echo Python 3.11 was not found. Install Python 3.11, then retry.
    pause
    exit /b 1
  )
)
".venv-football-vision\Scripts\python.exe" -m pip install --upgrade pip
".venv-football-vision\Scripts\python.exe" -m pip install -r requirements-football-vision.txt
if errorlevel 1 (
  echo Dependency installation failed. Read the error above.
  pause
  exit /b 1
)
start "" /b powershell -NoProfile -Command "Start-Sleep -Seconds 3; Start-Process 'http://127.0.0.1:8766/football-lab.html'"
".venv-football-vision\Scripts\python.exe" -m uvicorn football_vision.lab_server:app --host 127.0.0.1 --port 8766
pause
