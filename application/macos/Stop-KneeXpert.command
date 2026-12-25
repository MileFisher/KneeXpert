#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
APP_PATH_FILE="${HOME}/.kneexpert/app_path"
CANDIDATE_ROOT="$(cd "$(dirname "$0")/../.." 2>/dev/null && pwd || true)"
REPO_ROOT="$CANDIDATE_ROOT"
if [[ ! -f "${REPO_ROOT}/backend/app.py" && -f "$APP_PATH_FILE" ]]; then
  REPO_ROOT="$(head -n 1 "$APP_PATH_FILE" | tr -d '\r')"
fi
PID_FILE="${REPO_ROOT}/backend/data/kneexpert.pid"

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$PID" ]] && kill -0 "$PID" >/dev/null 2>&1; then
    kill "$PID" >/dev/null 2>&1 || true
    echo "Stopped KneeXpert local server (PID ${PID})."
  fi
  rm -f "$PID_FILE"
fi

if command -v lsof >/dev/null 2>&1; then
  for pid in $(lsof -tiTCP:"${PORT:-9000}" -sTCP:LISTEN 2>/dev/null || true); do
    if ps -ww -p "$pid" -o command= 2>/dev/null | grep -q "uvicorn app:app"; then
      kill "$pid" >/dev/null 2>&1 || true
      echo "Stopped KneeXpert server on port ${PORT:-9000} (PID ${pid})."
    fi
  done
fi

if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  (cd "$REPO_ROOT" && docker compose --profile local-ai down >/dev/null 2>&1 || true)
fi

echo "KneeXpert stopped."
