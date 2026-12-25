#!/usr/bin/env bash
set -euo pipefail

APP_PATH_FILE="${HOME}/.kneexpert/app_path"
CANDIDATE_ROOT="$(cd "$(dirname "$0")/../.." 2>/dev/null && pwd || true)"
REPO_ROOT=""

if [[ -n "$CANDIDATE_ROOT" && -f "${CANDIDATE_ROOT}/backend/app.py" ]]; then
  REPO_ROOT="$CANDIDATE_ROOT"
elif [[ -f "$APP_PATH_FILE" ]]; then
  SAVED_ROOT="$(head -n 1 "$APP_PATH_FILE" | tr -d '\r')"
  [[ -f "${SAVED_ROOT}/backend/app.py" ]] && REPO_ROOT="$SAVED_ROOT"
fi

if [[ -z "$REPO_ROOT" ]]; then
  echo "[KneeXpert] Could not locate your KneeXpert folder automatically."
  read -r -p "Enter path to your KneeXpert folder: " PICKED
  PICKED="${PICKED/#\~/$HOME}"
  if [[ -n "$PICKED" && -f "${PICKED}/backend/app.py" ]]; then
    mkdir -p "$(dirname "$APP_PATH_FILE")"
    printf '%s\n' "$PICKED" >"$APP_PATH_FILE"
    REPO_ROOT="$PICKED"
  else
    echo "KneeXpert folder not found (expected backend/app.py). Run ./scripts/setup.sh to configure." >&2
    exit 1
  fi
fi

BACKEND_DIR="${REPO_ROOT}/backend"
VENV_PY="${BACKEND_DIR}/.venv/bin/python"
PID_FILE="${BACKEND_DIR}/data/kneexpert.pid"
LOG_FILE="${BACKEND_DIR}/data/kneexpert.log"
PORT="${PORT:-9000}"
URL="http://localhost:${PORT}/?mode=desktop"

open_window() {
  for bin in google-chrome chromium chromium-browser microsoft-edge brave-browser; do
    if command -v "$bin" >/dev/null 2>&1; then
      nohup "$bin" "--app=${URL}" >/dev/null 2>&1 &
      return 0
    fi
  done
  xdg-open "$URL" >/dev/null 2>&1 || echo "Open ${URL} in your browser."
}

if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  open_window
  exit 0
fi

cd "$REPO_ROOT"

if [[ ! -x "$VENV_PY" ]]; then
  PY_BIN=""
  for cand in python3.11 python3.12 python3.13 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      PY_BIN="$(command -v "$cand")"
      break
    fi
  done
  if [[ -z "$PY_BIN" ]]; then
    echo "Python 3.11+ is required for first-time setup." >&2
    exit 1
  fi
  echo "[KneeXpert] First-time setup: creating local Python environment (no Docker required)..."
  "$PY_BIN" -m venv "${BACKEND_DIR}/.venv"
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_PY" -r "${BACKEND_DIR}/requirements.txt"
  else
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install --default-timeout=120 --retries 10 -r "${BACKEND_DIR}/requirements.txt"
  fi
fi

if [[ ! -f "${REPO_ROOT}/frontend/dist/index.html" ]]; then
  if command -v npm >/dev/null 2>&1; then
    echo "[KneeXpert] Building frontend bundle..."
    (cd "${REPO_ROOT}/frontend" && npm install --legacy-peer-deps && npm run build)
  else
    echo "Prebuilt frontend/dist is missing and npm is not installed." >&2
    exit 1
  fi
fi

mkdir -p "${BACKEND_DIR}/data"
export MODEL_SOURCE="${MODEL_SOURCE:-huggingface}"

# Auto-start free local Ollama if installed so Meditron3-8B clinical notes work offline.
if command -v ollama >/dev/null 2>&1 && ! curl -sf "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then
  nohup ollama serve >/dev/null 2>&1 &
fi

# Clean up any stale/unhealthy KneeXpert server still holding the port.
if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" >/dev/null 2>&1; then
    kill "$OLD_PID" >/dev/null 2>&1 || true
  fi
  rm -f "$PID_FILE"
fi
if command -v lsof >/dev/null 2>&1; then
  for pid in $(lsof -tiTCP:"${PORT}" -sTCP:LISTEN 2>/dev/null || true); do
    if ps -ww -p "$pid" -o args= 2>/dev/null | grep -q "uvicorn app:app"; then
      kill "$pid" >/dev/null 2>&1 || true
    fi
  done
  sleep 0.5
fi

(
  cd "$BACKEND_DIR"
  nohup "$VENV_PY" -m uvicorn app:app --host 127.0.0.1 --port "$PORT" >"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
)
SERVER_PID="$(cat "$PID_FILE" 2>/dev/null || true)"

echo "[KneeXpert] Starting local desktop service (no Docker)..."
ready=0
for _ in $(seq 1 45); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if [[ "$ready" -ne 1 ]]; then
  echo "KneeXpert failed to start. Recent log (${LOG_FILE}):" >&2
  tail -n 15 "$LOG_FILE" >&2 || true
  exit 1
fi

echo "KneeXpert Desktop is ready at ${URL}"
open_window
