#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODE=""
REBUILD=0

for arg in "$@"; do
  case "$arg" in
    --desktop) MODE="desktop" ;;
    --web)     MODE="web" ;;
    --rebuild) REBUILD=1 ;;
    -h|--help)
      echo "Usage: ./scripts/start-desktop.sh [--desktop | --web] [--rebuild]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --desktop, --web, or --rebuild)" >&2
      exit 1
      ;;
  esac
done

if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
  echo "Docker is not running. Start Docker Desktop (or the Docker daemon) and try again." >&2
  exit 1
fi

if [[ -z "$MODE" ]]; then
  echo "Choose how to launch KneeXpert:"
  echo "  [1] Desktop App (standalone window) [default]"
  echo "  [2] Localhost Website (browser tab)"
  read -r -p "Enter choice [1/2]: " choice || choice="1"
  case "${choice:-1}" in
    2) MODE="web" ;;
    *) MODE="desktop" ;;
  esac
fi

if [[ "$REBUILD" -eq 1 ]]; then
  docker compose up -d --build
else
  docker compose up -d
fi

echo "Waiting for local AI model (meditron3-8b) — first run downloads ~4.9 GB and caches it..."
docker compose logs -f ollama-init &
LOG_PID=$!
INIT_EXIT=$(docker wait kneexpert-ollama-init 2>/dev/null || echo 1)
kill "$LOG_PID" >/dev/null 2>&1 || true
wait "$LOG_PID" >/dev/null 2>&1 || true
if [[ "$INIT_EXIT" != "0" ]]; then
  echo "Local AI setup failed (exit $INIT_EXIT). Check: docker compose logs ollama-init" >&2
  exit 1
fi

echo "Waiting for KneeXpert API and UI..."
ready=0
for _ in $(seq 1 60); do
  if curl -sf http://localhost:9000/health >/dev/null 2>&1 && curl -sf http://localhost:8080 >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 2
done

if [[ "$ready" -ne 1 ]]; then
  echo "Services did not become ready within 120s. Check logs with: docker compose logs" >&2
  exit 1
fi

URL="http://localhost:8080"
echo "KneeXpert is ready (UI: ${URL} | API: http://localhost:9000/health | Local AI: meditron3-8b)"

if [[ "$MODE" == "web" ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    open "$URL"
  else
    xdg-open "$URL" >/dev/null 2>&1 || echo "Open ${URL} in your browser."
  fi
  exit 0
fi

# Desktop mode: launch in a standalone app window when a Chromium-based browser is available.
if [[ "$(uname -s)" == "Darwin" ]]; then
  for app in "Google Chrome" "Microsoft Edge" "Brave Browser" "Chromium"; do
    if [[ -d "/Applications/${app}.app" ]]; then
      open -na "$app" --args "--app=${URL}"
      exit 0
    fi
  done
  open "$URL"
else
  for bin in google-chrome chromium chromium-browser microsoft-edge brave-browser; do
    if command -v "$bin" >/dev/null 2>&1; then
      nohup "$bin" "--app=${URL}" >/dev/null 2>&1 &
      exit 0
    fi
  done
  xdg-open "$URL" >/dev/null 2>&1 || echo "Open ${URL} in your browser."
fi
