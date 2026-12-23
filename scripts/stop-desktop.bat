@echo off
cd /d "%~dp0\.."
docker compose --profile local-ai down
