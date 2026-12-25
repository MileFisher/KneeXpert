@echo off
setlocal EnableDelayedExpansion
set "APP_PATH_FILE=%USERPROFILE%\.kneexpert\app_path"
set "REPO_ROOT="
if exist "%~dp0\..\..\backend\app.py" (
  pushd "%~dp0\..\.."
  set "REPO_ROOT=!CD!"
  popd
) else if exist "%APP_PATH_FILE%" (
  set /p REPO_ROOT=<"%APP_PATH_FILE%"
)
if not "!REPO_ROOT!"=="" cd /d "!REPO_ROOT!"

set "PID_FILE=%CD%\backend\data\kneexpert.pid"
if exist "%PID_FILE%" (
  set /p PID=<"%PID_FILE%"
  if not "%PID%"=="" taskkill /PID %PID% /F /T >nul 2>&1
  del /f /q "%PID_FILE%" >nul 2>&1
  echo Stopped KneeXpert local server.
)

docker info >nul 2>&1
if not errorlevel 1 (
  docker compose --profile local-ai down >nul 2>&1
)

echo KneeXpert stopped.
pause
