@echo off
setlocal
cd /d "%~dp0\.."

set "MODE="
set "MODEL_SOURCE_CHOICE="
set "ENABLE_LOCAL_AI="
set "REBUILD="

:parse_args
if "%~1"=="" goto args_done
if "%~1"=="--desktop" set "MODE=desktop"
if "%~1"=="--web" set "MODE=web"
if "%~1"=="--hf" set "MODEL_SOURCE_CHOICE=huggingface"
if "%~1"=="--auto" set "MODEL_SOURCE_CHOICE=auto"
if "%~1"=="--local" set "MODEL_SOURCE_CHOICE=local"
if "%~1"=="--local-ai" set "ENABLE_LOCAL_AI=yes"
if "%~1"=="--no-local-ai" set "ENABLE_LOCAL_AI=no"
if "%~1"=="--rebuild" set "REBUILD=yes"
shift
goto parse_args
:args_done

docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Start Docker Desktop and try again.
  pause
  exit /b 1
)

echo.
echo ==================================================
echo           KneeXpert Launcher ^(Docker^)
echo ==================================================
echo.

if "%MODE%"=="" (
  echo 1^) Launch Mode:
  echo    [1] Desktop App ^(standalone window^)   [default]
  echo    [2] Localhost Website ^(browser tab^)
  set /p "c1=   Select [1-2]: "
  if "%c1%"=="2" (set "MODE=web") else (set "MODE=desktop")
  echo.
)

if "%MODEL_SOURCE_CHOICE%"=="" (
  echo 2^) X-ray ^& MRI Model Source ^(on-demand, no bulk download^):
  echo    [1] Hugging Face first ^(recommended^)  [default]
  echo    [2] Auto ^(local first, fallback to HF^)
  echo    [3] Local disk only ^(offline^)
  set /p "c2=   Select [1-3]: "
  if "%c2%"=="2" (
    set "MODEL_SOURCE_CHOICE=auto"
  ) else if "%c2%"=="3" (
    set "MODEL_SOURCE_CHOICE=local"
  ) else (
    set "MODEL_SOURCE_CHOICE=huggingface"
  )
  echo.
)

if "%ENABLE_LOCAL_AI%"=="" (
  echo 3^) Clinical Note Local AI ^(Ollama meditron3-8b^):
  echo    [1] Skip for now ^(fast start, no 4.9 GB download^)  [default]
  echo    [2] Start bundled Ollama ^& pull meditron3-8b
  set /p "c3=   Select [1-2]: "
  if "%c3%"=="2" (set "ENABLE_LOCAL_AI=yes") else (set "ENABLE_LOCAL_AI=no")
  echo.
)

if "%REBUILD%"=="" (
  echo 4^) Container Build:
  echo    [1] Quick start ^(use cached images^)   [default]
  echo    [2] Rebuild Docker images
  set /p "c4=   Select [1-2]: "
  if "%c4%"=="2" (set "REBUILD=yes") else (set "REBUILD=no")
  echo.
)

set "MODEL_SOURCE=%MODEL_SOURCE_CHOICE%"

echo --------------------------------------------------
echo   Mode         : %MODE%
echo   Model Source : %MODEL_SOURCE% ^(loaded on demand^)
echo   Local AI     : %ENABLE_LOCAL_AI%
echo   Rebuild      : %REBUILD%
echo --------------------------------------------------
echo.

set "PROFILE_ARGS="
if "%ENABLE_LOCAL_AI%"=="yes" set "PROFILE_ARGS=--profile local-ai"

set "BUILD_ARGS="
if "%REBUILD%"=="yes" set "BUILD_ARGS=--build"

docker compose %PROFILE_ARGS% up -d %BUILD_ARGS%
if errorlevel 1 (
  echo Failed to start containers. Run: docker compose logs
  pause
  exit /b 1
)

if "%ENABLE_LOCAL_AI%"=="yes" (
  echo Waiting for local AI model ^(meditron3-8b^) - first run downloads ~4.9 GB and caches it...
  docker compose --profile local-ai logs -f ollama-init
  for /f "delims=" %%i in ('docker inspect -f "{{.State.ExitCode}}" kneexpert-ollama-init 2^>nul') do set "INIT_EXIT=%%i"
  if not "%INIT_EXIT%"=="0" (
    echo Local AI setup failed. Run: docker compose --profile local-ai logs ollama-init
    pause
    exit /b 1
  )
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
if "%MODE%"=="desktop" set "URL=http://localhost:8080/?mode=desktop"
echo KneeXpert is ready! ^(UI: %URL% ^| API: http://localhost:9000/health ^| Models: %MODEL_SOURCE%^)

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
