@echo off
setlocal EnableDelayedExpansion
set "APP_PATH_FILE=%USERPROFILE%\.kneexpert\app_path"
set "REPO_ROOT="

if exist "%~dp0\..\..\backend\app.py" (
  pushd "%~dp0\..\.."
  set "REPO_ROOT=!CD!"
  popd
) else if exist "%APP_PATH_FILE%" (
  set /p SAVED_ROOT=<"%APP_PATH_FILE%"
  if exist "!SAVED_ROOT!\backend\app.py" set "REPO_ROOT=!SAVED_ROOT!"
)

if "!REPO_ROOT!"=="" (
  echo [KneeXpert] Could not locate your KneeXpert folder automatically.
  set /p "PICKED=Enter full path to your KneeXpert folder: "
  if exist "!PICKED!\backend\app.py" (
    if not exist "%USERPROFILE%\.kneexpert" mkdir "%USERPROFILE%\.kneexpert"
    >"%APP_PATH_FILE%" echo !PICKED!
    set "REPO_ROOT=!PICKED!"
  ) else (
    echo KneeXpert folder not found ^(expected backend\app.py^). Run scripts\setup.bat to configure.
    pause
    exit /b 1
  )
)

cd /d "!REPO_ROOT!"
set "BACKEND_DIR=!REPO_ROOT!\backend"
set "VENV_PY=%BACKEND_DIR%\.venv\Scripts\python.exe"
set "PID_FILE=%BACKEND_DIR%\data\kneexpert.pid"
set "LOG_FILE=%BACKEND_DIR%\data\kneexpert.log"
set "PORT=9000"
set "URL=http://localhost:%PORT%/?mode=desktop"

rem If already running and healthy, open desktop window immediately.
curl -sf "http://127.0.0.1:%PORT%/health" >nul 2>&1
if not errorlevel 1 goto open_app

if not exist "%VENV_PY%" (
  where python >nul 2>&1
  if errorlevel 1 (
    echo Python 3.11+ is required for first-time setup.
    echo Download Python from https://www.python.org/downloads/ ^(check "Add python.exe to PATH"^).
    pause
    exit /b 1
  )
  echo [KneeXpert] First-time setup: creating local Python environment ^(no Docker required^)...
  python -m venv "%BACKEND_DIR%\.venv"
  if errorlevel 1 (
    echo Failed to create virtual environment.
    pause
    exit /b 1
  )
  where uv >nul 2>&1
  if not errorlevel 1 (
    uv pip install --python "%VENV_PY%" -r "%BACKEND_DIR%\requirements.txt"
  ) else (
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install --default-timeout=120 --retries 10 -r "%BACKEND_DIR%\requirements.txt"
  )
  if errorlevel 1 (
    echo Dependency installation failed. Check your internet connection for first-time setup.
    pause
    exit /b 1
  )
)

if not exist "%REPO_ROOT%\frontend\dist\index.html" (
  where npm >nul 2>&1
  if errorlevel 1 (
    echo Prebuilt frontend\dist is missing and npm is not installed.
    pause
    exit /b 1
  )
  echo [KneeXpert] Building frontend bundle...
  pushd "%REPO_ROOT%\frontend"
  call npm install --legacy-peer-deps && call npm run build
  popd
)

if not exist "%BACKEND_DIR%\data" mkdir "%BACKEND_DIR%\data"
if "%MODEL_SOURCE%"=="" set "MODEL_SOURCE=huggingface"

rem Auto-start free local Ollama if installed so Meditron3-8B clinical notes work offline.
where ollama >nul 2>&1
if not errorlevel 1 (
  curl -sf "http://127.0.0.1:11434/api/tags" >nul 2>&1
  if errorlevel 1 start "" /B ollama serve >nul 2>&1
)

rem Stop any stale KneeXpert PID before starting a fresh server.
if exist "%PID_FILE%" (
  set /p OLD_PID=<"%PID_FILE%"
  if not "!OLD_PID!"=="" taskkill /PID !OLD_PID! /F /T >nul 2>&1
  del /f /q "%PID_FILE%" >nul 2>&1
)

echo [KneeXpert] Starting local desktop service ^(no Docker^)...
powershell -NoProfile -Command "$p = Start-Process -FilePath '%VENV_PY%' -ArgumentList '-m','uvicorn','app:app','--host','127.0.0.1','--port','%PORT%' -WorkingDirectory '%BACKEND_DIR%' -WindowStyle Hidden -RedirectStandardOutput '%LOG_FILE%' -RedirectStandardError '%BACKEND_DIR%\data\kneexpert.err.log' -PassThru; Set-Content -Path '%PID_FILE%' -Value $p.Id"

set /a tries=0
:wait_loop
set /a tries+=1
curl -sf "http://127.0.0.1:%PORT%/health" >nul 2>&1 && goto open_app
if %tries% GEQ 45 (
  echo KneeXpert did not start within 45s. Check log: %LOG_FILE%
  pause
  exit /b 1
)
timeout /t 1 /nobreak >nul
goto wait_loop

:open_app
echo KneeXpert Desktop is ready at %URL%

where msedge >nul 2>&1
if not errorlevel 1 (
  start "" msedge --app=%URL%
  exit /b 0
)

where chrome >nul 2>&1
if not errorlevel 1 (
  start "" chrome --app=%URL%
  exit /b 0
)

start "" "%URL%"
