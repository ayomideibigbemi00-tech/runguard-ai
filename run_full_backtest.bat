@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Create the environment by running run_website.bat first.
  exit /b 1
)
.venv\Scripts\python.exe scripts\run_full_backtest.py %*
if errorlevel 2 (
  echo.
  echo BACKTEST INCOMPLETE. Check the errors above.
  exit /b 2
)
echo.
echo BACKTEST COMPLETE.
endlocal
