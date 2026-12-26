"""Readiness reporting for the clinical-note layer, safe to call from /health.

``/health`` is hit by the frontend on page load, so every probe here is bounded.
The generation host is the dangerous one: it may be a rented GPU box that is
switched off, and a naive synchronous probe against a dead host would hang the
whole dashboard. So the probe is async, has a short timeout, and its result is
cached for a while — a health check must never cost more than it reports.

Model-weight presence is reported from the HuggingFace cache *without loading
anything*, so an operator can see before a demo whether the first request will
stall on a multi-hundred-megabyte download.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from rag.config import (
    EMBED_MODEL,
    INDEX_DIR,
    LLM_PROBE_CACHE_TTL_S,
    HTTP_CONNECT_TIMEOUT_S,
    LLM_PROBE_TIMEOUT_S,
    NLI_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    rag_corpus_chunk_count,
    rag_index_ready,
)
from rag.ollama_client import (
    find_installed_meditron_model,
    get_hf_llm_base_url,
    get_hf_llm_model,
    get_hf_token,
    get_llm_provider,
)
from rag.trulens_layer import trulens_status

_probe_cache: dict[str, Any] = {"at": 0.0, "value": None}


def invalidate_probe_cache() -> None:
    _probe_cache["at"] = 0.0
    _probe_cache["value"] = None


def _hf_cache_dir_name(repo_id: str) -> str:
    return "models--" + repo_id.replace("/", "--")


def model_weights_cached() -> dict[str, bool]:
    """Whether each local model is already in the HuggingFace cache.

    Nothing is loaded and nothing is downloaded — this only looks for the cache
    directory, so it is cheap enough for a health check.
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        cache_root = HF_HUB_CACHE
    except ImportError:  # pragma: no cover - huggingface_hub is a hard dep
        return {"embedder": False, "nli": False}

    from pathlib import Path

    root = Path(cache_root)
    return {
        "embedder": (root / _hf_cache_dir_name(EMBED_MODEL)).is_dir(),
        "nli": (root / _hf_cache_dir_name(NLI_MODEL)).is_dir(),
    }


async def probe_llm(force: bool = False) -> dict[str, Any]:
    """Check whether the generation host is reachable and has the model.

    Cached for :data:`LLM_PROBE_CACHE_TTL_S`. Never raises: an unreachable host
    is a reported state, not an error, because the note layer degrades rather
    than failing when generation is unavailable.
    """
    now = time.monotonic()
    cached = _probe_cache["value"]
    fresh = now - _probe_cache["at"] < LLM_PROBE_CACHE_TTL_S
    if not force and cached is not None and fresh:
        return dict(cached)

    pref = get_llm_provider()
    hf_tok = get_hf_token()

    if pref == "huggingface":
        result = {
            "available": bool(hf_tok),
            "model_present": bool(hf_tok),
            "models": [get_hf_llm_model()] if hf_tok else [],
            "provider": "huggingface",
            "model": get_hf_llm_model(),
            "base_url": get_hf_llm_base_url(),
            "error": None if hf_tok else "Add a Hugging Face token in Settings → System to use Hugging Face Inference.",
        }
        _probe_cache["at"] = now
        _probe_cache["value"] = result
        return dict(result)

    result: dict[str, Any] = {
        "available": False,
        "model_present": False,
        "models": [],
        "provider": "ollama",
        "model": OLLAMA_MODEL,
        "base_url": OLLAMA_BASE_URL,
        "error": None,
    }
    try:
        timeout = httpx.Timeout(
            LLM_PROBE_TIMEOUT_S, connect=HTTP_CONNECT_TIMEOUT_S
        )
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
            payload = response.json()
        names = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        result["available"] = True
        result["models"] = names
        matched = find_installed_meditron_model(names, OLLAMA_MODEL)
        result["model_present"] = matched is not None
        if matched:
            result["model"] = matched
        else:
            found_hint = f" (found: {', '.join(names[:4])})" if names else " (no models installed yet)"
            result["error"] = (
                f"Ollama is running{found_hint}, but Meditron is not installed yet. "
                "Follow the install steps below, then click Verify Meditron."
            )
    except (httpx.HTTPError, ValueError, KeyError):
        if pref == "auto" and hf_tok:
            result.update({
                "available": True,
                "model_present": True,
                "models": [get_hf_llm_model()],
                "provider": "huggingface",
                "model": get_hf_llm_model(),
                "base_url": get_hf_llm_base_url(),
                "error": None,
            })
        else:
            result["error"] = (
                f"Ollama is not reachable at {OLLAMA_BASE_URL}. "
                "Start the Ollama app (or run 'ollama serve'), then click Verify Meditron."
            )

    _probe_cache["at"] = now
    _probe_cache["value"] = result
    return dict(result)


async def rag_health() -> dict[str, Any]:
    """The clinical-note layer's slice of ``/health``.

    Field naming follows the convention already used for model weights:
    ``<thing>_available`` / ``<thing>_ready`` booleans alongside the detail.
    """
    llm = await probe_llm()
    cached = model_weights_cached()
    chunk_count = rag_corpus_chunk_count()

    return {
        "rag_index_ready": rag_index_ready(),
        "rag_index_path": str(INDEX_DIR),
        "rag_chunk_count": chunk_count,
        "rag_models_cached": cached,
        "rag_models_ready": all(cached.values()),
        "llm_provider": llm.get("provider", get_llm_provider()),
        "llm_provider_setting": get_llm_provider(),
        "hf_llm_model": get_hf_llm_model(),
        "hf_token_configured": bool(get_hf_token()),
        "llm_available": llm["available"],
        "llm_model": llm.get("model", OLLAMA_MODEL),
        "llm_model_present": llm["model_present"],
        "llm_base_url": llm.get("base_url", OLLAMA_BASE_URL),
        "llm_error": llm["error"],
        **trulens_status(),
    }
