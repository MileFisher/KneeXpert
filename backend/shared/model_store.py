"""Model weight resolution — supports local disk, Hugging Face Hub, or auto."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

VALID_SOURCES = ("auto", "local", "huggingface")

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


def get_model_source() -> str:
    raw = os.getenv("MODEL_SOURCE", "auto").strip().lower()
    return raw if raw in VALID_SOURCES else "auto"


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
