#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MODE=""
MODEL_SOURCE_CHOICE=""
ENABLE_LOCAL_AI=""
REBUILD=""

for arg in "$@"; do
  case "$arg" in
    --desktop)     MODE="desktop" ;;
    --web)         MODE="web" ;;
    --hf)          MODEL_SOURCE_CHOICE="huggingface" ;;
    --auto)        MODEL_SOURCE_CHOICE="auto" ;;
    --local)       MODEL_SOURCE_CHOICE="local" ;;
    --local-ai)    ENABLE_LOCAL_AI="yes" ;;
    --no-local-ai) ENABLE_LOCAL_AI="no" ;;
    --rebuild)     REBUILD="yes" ;;
    -h|--help)
      echo "Usage: ./scripts/start-desktop.sh [OPTIONS]"
      echo "  --desktop | --web          Launch as standalone desktop window or browser tab"
      echo "  --hf | --auto | --local    Model source (default: huggingface)"
      echo "  --local-ai | --no-local-ai Enable or skip bundled Ollama (meditron3-8b)"
      echo "  --rebuild                  Rebuild Docker images before starting"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (run with --help)" >&2
      exit 1
      ;;
  esac
done

if ! command -v docker >/dev/null 2>&1 || ! docker info >/dev/null 2>&1; then
  echo "Docker is not running. Start Docker Desktop (or the Docker daemon) and try again." >&2
  exit 1
fi

echo ""
echo "=================================================="
echo "          KneeXpert Launcher (Docker)"
echo "=================================================="
echo ""

if [[ -z "$MODE" ]]; then
  echo "1) Launch Mode:"
  echo "   [1] Desktop App (standalone window)   [default]"
  echo "   [2] Localhost Website (browser tab)"
  read -r -p "   Select [1-2]: " c || c="1"
  case "${c:-1}" in
    2) MODE="web" ;;
    *) MODE="desktop" ;;
  esac
  echo ""
fi

if [[ -z "$MODEL_SOURCE_CHOICE" ]]; then
  echo "2) X-ray & MRI Model Source (on-demand, no bulk download):"
  echo "   [1] Hugging Face first (recommended)  [default]"
  echo "   [2] Auto (local first, fallback to HF)"
  echo "   [3] Local disk only (offline)"
  read -r -p "   Select [1-3]: " c || c="1"
  case "${c:-1}" in
    2) MODEL_SOURCE_CHOICE="auto" ;;
    3) MODEL_SOURCE_CHOICE="local" ;;
    *) MODEL_SOURCE_CHOICE="huggingface" ;;
  esac
  echo ""
fi

if [[ -z "$ENABLE_LOCAL_AI" ]]; then
  echo "3) Clinical Note Local AI (Ollama meditron3-8b):"
  echo "   [1] Skip for now (fast start, no 4.9 GB download)  [default]"
  echo "   [2] Start bundled Ollama & pull meditron3-8b"
  read -r -p "   Select [1-2]: " c || c="1"
  case "${c:-1}" in
    2) ENABLE_LOCAL_AI="yes" ;;
    *) ENABLE_LOCAL_AI="no" ;;
  esac
  echo ""
fi

if [[ -z "$REBUILD" ]]; then
  echo "4) Container Build:"
  echo "   [1] Quick start (use cached images)   [default]"
  echo "   [2] Rebuild Docker images"
  read -r -p "   Select [1-2]: " c || c="1"
  case "${c:-1}" in
    2) REBUILD="yes" ;;
    *) REBUILD="no" ;;
  esac
  echo ""
fi

export MODEL_SOURCE="$MODEL_SOURCE_CHOICE"

echo "--------------------------------------------------"
echo "  Mode         : ${MODE}"
echo "  Model Source : ${MODEL_SOURCE} (loaded on demand)"
echo "  Local AI     : ${ENABLE_LOCAL_AI}"
echo "  Rebuild      : ${REBUILD}"
echo "--------------------------------------------------"
echo ""

COMPOSE_ARGS=()
[[ "$ENABLE_LOCAL_AI" == "yes" ]] && COMPOSE_ARGS+=(--profile local-ai)
UP_ARGS=(up -d)
[[ "$REBUILD" == "yes" ]] && UP_ARGS+=(--build)

docker compose "${COMPOSE_ARGS[@]}" "${UP_ARGS[@]}"

if [[ "$ENABLE_LOCAL_AI" == "yes" ]]; then
  echo "Waiting for local AI model (meditron3-8b) — first run downloads ~4.9 GB and caches it..."
  docker compose --profile local-ai logs -f ollama-init &
  LOG_PID=$!
  INIT_EXIT=$(docker wait kneexpert-ollama-init 2>/dev/null || echo 1)
  kill "$LOG_PID" >/dev/null 2>&1 || true
  wait "$LOG_PID" >/dev/null 2>&1 || true
  if [[ "$INIT_EXIT" != "0" ]]; then
    echo "Local AI setup failed (exit $INIT_EXIT). Check: docker compose --profile local-ai logs ollama-init" >&2
    exit 1
  fi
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
[[ "$MODE" == "desktop" ]] && URL="http://localhost:8080/?mode=desktop"
echo "KneeXpert is ready! (UI: ${URL} | API: http://localhost:9000/health | Models: ${MODEL_SOURCE})"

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
