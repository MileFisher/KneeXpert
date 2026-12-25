#!/usr/bin/env bash
set -euo pipefail

PY_BIN=""
for cand in python3.11 python3.12 python3.13 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PY_BIN="$(command -v "$cand")"
    break
  fi
done

if [[ -z "$PY_BIN" ]]; then
  echo "Python 3.11+ is required to run KneeXpert setup." >&2
  echo "Install Python from https://www.python.org/downloads/ and try again." >&2
  exit 1
fi

exec "$PY_BIN" "$(cd "$(dirname "$0")" && pwd)/setup.py" "$@"
