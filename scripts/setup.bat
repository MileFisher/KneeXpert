@echo off
setlocal
where python >nul 2>&1
if errorlevel 1 (
  echo Python 3.11+ is required to run KneeXpert setup.
  echo Download Python from https://www.python.org/downloads/ ^(check "Add python.exe to PATH"^).
  pause
  exit /b 1
)
python "%~dp0setup.py" %*
