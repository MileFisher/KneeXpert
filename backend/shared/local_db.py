"""Lightweight SQLite persistence for KneeXpert desktop settings and patient records."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "kneexpert.db"


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            id TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_setting(key: str, default: str | None = None, db_path: Path | None = None) -> str | None:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else default


def set_setting(key: str, value: str, db_path: Path | None = None) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, _now_iso()),
        )
        conn.commit()


def list_patients(db_path: Path | None = None) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT payload FROM patients ORDER BY updated_at DESC"
        ).fetchall()
    result: list[dict[str, Any]] = []
    for (raw,) in rows:
        try:
            result.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return result


def upsert_patient(patient: dict[str, Any], db_path: Path | None = None) -> dict[str, Any]:
    pid = str(patient.get("id") or "").strip()
    if not pid:
        raise ValueError("Patient record must include a non-empty 'id'.")
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO patients (id, payload, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET payload = excluded.payload, updated_at = excluded.updated_at
            """,
            (pid, json.dumps(patient, ensure_ascii=False), _now_iso()),
        )
        conn.commit()
    return patient


def sync_patients(incoming: list[dict[str, Any]], db_path: Path | None = None) -> list[dict[str, Any]]:
    """Seed missing patients into SQLite without overwriting existing confirmed records."""
    with _connect(db_path) as conn:
        existing_rows = conn.execute("SELECT id, payload FROM patients").fetchall()
        existing: dict[str, dict[str, Any]] = {}
        for pid, raw in existing_rows:
            try:
                existing[pid] = json.loads(raw)
            except json.JSONDecodeError:
                continue

        now = _now_iso()
        for item in incoming:
            pid = str(item.get("id") or "").strip()
            if not pid:
                continue
            cur = existing.get(pid)
            if cur is None:
                conn.execute(
                    "INSERT INTO patients (id, payload, updated_at) VALUES (?, ?, ?)",
                    (pid, json.dumps(item, ensure_ascii=False), now),
                )
                existing[pid] = item
            else:
                # Upgrade shell reports only when stored record has no findings yet
                cur_findings = (cur.get("report") or {}).get("findings") or []
                inc_findings = (item.get("report") or {}).get("findings") or []
                if not cur_findings and inc_findings:
                    cur["report"] = item["report"]
                    conn.execute(
                        "UPDATE patients SET payload = ?, updated_at = ? WHERE id = ?",
                        (json.dumps(cur, ensure_ascii=False), now, pid),
                    )
        conn.commit()
    return list_patients(db_path)
