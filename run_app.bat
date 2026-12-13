@echo off
REM Starts the Sign Language Translator website. Double-click this file.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating .venv with Python 3.11 ...
  py -3.11 -m venv .venv || python -m venv .venv
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install -r requirements.txt
)
echo.
echo Open http://127.0.0.1:8000 in Chrome or Edge. Press Ctrl+C to stop.
start "" cmd /c "timeout /t 4 /nobreak >nul && start http://127.0.0.1:8000"
.venv\Scripts\python.exe -m uvicorn app.main:app
pause
