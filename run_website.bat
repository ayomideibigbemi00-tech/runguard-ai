@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment...
  py -3.11 -m venv .venv >nul 2>&1
  if errorlevel 1 py -m venv .venv
  if errorlevel 1 exit /b 1
)
echo Checking/installing runtime dependencies...
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
echo Starting RunGuard AI on http://127.0.0.1:8765
echo Keep this window open while using the site.
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765
endlocal
