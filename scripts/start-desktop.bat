@echo off
setlocal
cd /d "%~dp0\.."

set "MODE="
set "REBUILD=0"

:parse_args
if "%~1"=="" goto args_done
if "%~1"=="--desktop" set "MODE=desktop"
if "%~1"=="--web" set "MODE=web"
if "%~1"=="--rebuild" set "REBUILD=1"
shift
goto parse_args
:args_done

docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Start Docker Desktop and try again.
  pause
  exit /b 1
)

if "%MODE%"=="" (
  echo Choose how to launch KneeXpert:
  echo   [1] Desktop App ^(standalone window^) [default]
  echo   [2] Localhost Website ^(browser tab^)
  set /p "choice=Enter choice [1/2]: "
  if "%choice%"=="2" (
    set "MODE=web"
  ) else (
    set "MODE=desktop"
  )
)

if "%REBUILD%"=="1" (
  docker compose up -d --build
) else (
  docker compose up -d
)
if errorlevel 1 (
  echo Failed to start containers. Run: docker compose logs
  pause
  exit /b 1
)

echo Waiting for local AI model ^(meditron3-8b^) - first run downloads ~4.9 GB and caches it...
docker compose logs -f ollama-init
for /f "delims=" %%i in ('docker inspect -f "{{.State.ExitCode}}" kneexpert-ollama-init 2^>nul') do set "INIT_EXIT=%%i"
if not "%INIT_EXIT%"=="0" (
  echo Local AI setup failed. Run: docker compose logs ollama-init
  pause
  exit /b 1
)

echo Waiting for KneeXpert API and UI...
set /a tries=0
:wait_loop
set /a tries+=1
curl -sf http://localhost:9000/health >nul 2>&1 && curl -sf http://localhost:8080 >nul 2>&1 && goto ready
if %tries% GEQ 60 (
  echo Services did not become ready within 120s. Run: docker compose logs
  pause
  exit /b 1
)
timeout /t 2 /nobreak >nul
goto wait_loop

:ready
set "URL=http://localhost:8080"
echo KneeXpert is ready ^(UI: %URL% ^| API: http://localhost:9000/health ^| Local AI: meditron3-8b^)

if "%MODE%"=="web" (
  start "" "%URL%"
  exit /b 0
)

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
