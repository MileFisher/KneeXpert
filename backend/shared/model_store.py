"""Model weight resolution & on-demand local downloader (Hugging Face vs local disk)."""

from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from shared.local_db import get_setting, set_setting

BACKBONE_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(BACKBONE_ROOT / ".env")

XRAY_DIR = BACKBONE_ROOT / "xray" / "models"
MRI_DIR = BACKBONE_ROOT / "mri" / "models"

VALID_SOURCES = ("huggingface", "auto", "local")

HF_XRAY_FILES: tuple[str, ...] = (
    "convnext_tiny_weighted_smoothed.safetensors",
    "densenet201-deep_mlp_v1.pth",
    "densenet201-deep_mlp_v2.pth",
    "densenet201-standard_heap.pth",
    "densenet201_weighted_smoothed.safetensors",
    "efficientnet_b3_weighted_smoothed.safetensors",
    "resnet101-linear_head.pth",
    "resnet50-deep_mlp.pth",
    "resnet50-dropout_regularised.pth",
    "resnet50_weighted_smoothed.safetensors",
    "swin_tiny_weighted_smoothed.safetensors",
    "vgg19-batch_normalised.pth",
    "vgg19-standard_head.pth",
)

HF_MRI_FILES: tuple[str, ...] = (
    "best_macs_net.pth",
    "best_deit_small_multilabel_main.pth",
)

_download_lock = threading.Lock()
_download_state: dict[str, Any] = {
    "running": False,
    "completed": 0,
    "total": 0,
    "current_file": None,
    "downloaded": [],
    "failed": [],
    "error": None,
}


def get_model_source() -> str:
    env_raw = os.getenv("MODEL_SOURCE", "").strip().lower()
    db_raw = (get_setting("model_source") or "").strip().lower()
    # Runtime setting persisted via Desktop Settings overrides the default env when set.
    if db_raw in VALID_SOURCES:
        return db_raw
    if env_raw in VALID_SOURCES:
        return env_raw
    return "huggingface"


def set_model_source(source: str) -> str:
    cleaned = source.strip().lower()
    if cleaned not in VALID_SOURCES:
        raise ValueError(f"Invalid model_source '{source}'. Must be one of {VALID_SOURCES}.")
    set_setting("model_source", cleaned)
    return cleaned


def get_hf_repo() -> str:
    return os.getenv("HF_MODEL_REPO", "qchau/kneexpert-models").strip()


def _known_hf_files(subdir: str) -> tuple[str, ...]:
    if subdir == "xray":
        return HF_XRAY_FILES
    if subdir == "mri":
        return HF_MRI_FILES
    return ()


def model_is_available(subdir: str, filename: str, local_dir: Path) -> bool:
    source = get_model_source()
    local_exists = (local_dir / filename).is_file()
    if source == "local":
        return local_exists
    if source == "auto" and local_exists:
        return True
    if source in ("auto", "huggingface") and get_hf_repo():
        return filename in _known_hf_files(subdir)
    return False


def model_origin(subdir: str, filename: str, local_dir: Path) -> str:
    if get_model_source() != "huggingface" and (local_dir / filename).is_file():
        return "local"
    return "huggingface"


def resolve_model_path(subdir: str, filename: str, local_dir: Path) -> Path:
    source = get_model_source()
    local_path = local_dir / filename
    if source == "local":
        if not local_path.is_file():
            raise FileNotFoundError(
                f"Local model not found (MODEL_SOURCE=local): {local_path}"
            )
        return local_path
    if source == "auto" and local_path.is_file():
        return local_path

    repo_id = get_hf_repo()
    if not repo_id:
        raise FileNotFoundError(f"Model not found locally and HF_MODEL_REPO is empty: {filename}")

    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(
        repo_id=repo_id,
        filename=f"{subdir}/{filename}",
        token=os.getenv("HF_TOKEN") or None,
    )
    return Path(cached)


def local_download_inventory(
    xray_dir: Path | None = None,
    mri_dir: Path | None = None,
) -> dict[str, Any]:
    xdir = xray_dir or XRAY_DIR
    mdir = mri_dir or MRI_DIR
    items: list[dict[str, Any]] = []
    for subdir, base_dir, files in (("xray", xdir, HF_XRAY_FILES), ("mri", mdir, HF_MRI_FILES)):
        for fname in files:
            path = base_dir / fname
            exists = path.is_file()
            items.append({
                "subdir": subdir,
                "filename": fname,
                "downloaded": exists,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 1) if exists else None,
            })
    downloaded_count = sum(1 for item in items if item["downloaded"])
    return {
        "total": len(items),
        "downloaded": downloaded_count,
        "all_downloaded": downloaded_count == len(items),
        "items": items,
    }


def get_download_status() -> dict[str, Any]:
    with _download_lock:
        return dict(_download_state)


def _download_worker(
    targets: list[tuple[str, str, Path]],
    repo_id: str,
) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except Exception as exc:
        with _download_lock:
            _download_state["running"] = False
            _download_state["error"] = str(exc)
        return

    token = os.getenv("HF_TOKEN") or None
    for subdir, fname, dest_dir in targets:
        with _download_lock:
            _download_state["current_file"] = f"{subdir}/{fname}"
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / fname
            if not dest_path.is_file():
                cached = hf_hub_download(repo_id=repo_id, filename=f"{subdir}/{fname}", token=token)
                tmp_path = dest_dir / f".{fname}.tmp"
                shutil.copy2(cached, tmp_path)
                tmp_path.replace(dest_path)
            with _download_lock:
                _download_state["downloaded"].append(f"{subdir}/{fname}")
                _download_state["completed"] += 1
        except Exception as exc:
            with _download_lock:
                _download_state["failed"].append({"file": f"{subdir}/{fname}", "error": str(exc)})
                _download_state["completed"] += 1

    with _download_lock:
        _download_state["running"] = False
        _download_state["current_file"] = None


def start_local_download(
    filenames: list[str] | None = None,
    xray_dir: Path | None = None,
    mri_dir: Path | None = None,
) -> dict[str, Any]:
    """Download missing (or selected) HF checkpoints into local backend/*/models/ directories."""
    xdir = xray_dir or XRAY_DIR
    mdir = mri_dir or MRI_DIR
    wanted = set(filenames) if filenames else None

    targets: list[tuple[str, str, Path]] = []
    for subdir, base_dir, files in (("xray", xdir, HF_XRAY_FILES), ("mri", mdir, HF_MRI_FILES)):
        for fname in files:
            if wanted is not None and fname not in wanted:
                continue
            if not (base_dir / fname).is_file():
                targets.append((subdir, fname, base_dir))

    with _download_lock:
        if _download_state["running"]:
            return dict(_download_state)
        _download_state.update({
            "running": bool(targets),
            "completed": 0,
            "total": len(targets),
            "current_file": targets[0][0] + "/" + targets[0][1] if targets else None,
            "downloaded": [],
            "failed": [],
            "error": None,
        })
        snapshot = dict(_download_state)

    if targets:
        t = threading.Thread(
            target=_download_worker,
            args=(targets, get_hf_repo()),
            daemon=True,
        )
        t.start()
    return snapshot
