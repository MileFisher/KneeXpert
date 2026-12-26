"""HTTP client for clinical-note LLM generation (local Ollama or Hugging Face Router).

Generation can run on a local/remote Ollama host (``meditron3-8b``) OR via the
Hugging Face Inference Router (OpenAI-compatible ``/v1/chat/completions``) so
lightweight machines do not need to download a 4.9 GB GGUF model locally.
"""

from __future__ import annotations

import os
from typing import Any

import httpx

from rag.config import (
    GEN_SEED,
    HTTP_CONNECT_TIMEOUT_S,
    LLM_PROBE_TIMEOUT_S,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TIMEOUT_S,
)
from shared.local_db import get_setting, set_setting

VALID_LLM_PROVIDERS = ("ollama", "auto", "huggingface")
DEFAULT_HF_LLM_MODEL = os.getenv("HF_LLM_MODEL", "meta-llama/Llama-3.1-8B-Instruct").strip()
DEFAULT_HF_LLM_BASE_URL = os.getenv("HF_LLM_BASE_URL", "https://router.huggingface.co/v1").strip().rstrip("/")
MEDITRON_GGUF_REF = "hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M"
MEDITRON_STOP_TOKENS = ["<|eot_id|>", "<|end_of_text|>", "<|start_header_id|>"]


class OllamaUnavailable(RuntimeError):
    """The generation host could not be reached or rejected authentication."""


class OllamaTimeout(RuntimeError):
    """The host accepted the request but did not finish in time."""


def get_llm_provider() -> str:
    db_val = (get_setting("llm_provider") or "").strip().lower()
    if db_val in VALID_LLM_PROVIDERS:
        return db_val
    env_val = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    return env_val if env_val in VALID_LLM_PROVIDERS else "ollama"


def set_llm_provider(provider: str) -> str:
    cleaned = provider.strip().lower()
    if cleaned not in VALID_LLM_PROVIDERS:
        raise ValueError(f"Invalid llm_provider '{provider}'. Choose from {VALID_LLM_PROVIDERS}.")
    set_setting("llm_provider", cleaned)
    return cleaned


def get_hf_llm_model() -> str:
    return (get_setting("hf_llm_model") or os.getenv("HF_LLM_MODEL") or DEFAULT_HF_LLM_MODEL).strip()


def set_hf_llm_model(model_id: str) -> str:
    cleaned = model_id.strip() or DEFAULT_HF_LLM_MODEL
    set_setting("hf_llm_model", cleaned)
    return cleaned


def get_hf_llm_base_url() -> str:
    return (
        get_setting("hf_llm_base_url")
        or os.getenv("HF_LLM_BASE_URL")
        or DEFAULT_HF_LLM_BASE_URL
    ).strip().rstrip("/")


def get_hf_token() -> str | None:
    tok = (get_setting("hf_token") or os.getenv("HF_TOKEN") or "").strip()
    if tok:
        return tok
    try:
        from huggingface_hub import get_token

        cli_tok = get_token()
        return cli_tok.strip() if cli_tok else None
    except Exception:
        return None


def set_hf_token(token: str) -> None:
    set_setting("hf_token", token.strip())


def _timeout(total_s: float) -> httpx.Timeout:
    return httpx.Timeout(total_s, connect=HTTP_CONNECT_TIMEOUT_S)


def list_ollama_models(timeout_s: float = LLM_PROBE_TIMEOUT_S) -> list[str] | None:
    """Return installed Ollama model names, or None if Ollama is unreachable."""
    try:
        with httpx.Client(timeout=_timeout(timeout_s)) as client:
            response = client.get(f"{OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
            payload = response.json()
        return [str(m.get("name", "")) for m in payload.get("models", []) if m.get("name")]
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def find_installed_meditron_model(
    names: list[str],
    preferred: str = OLLAMA_MODEL,
) -> str | None:
    """Match the configured Meditron model, or fall back to another installed Meditron build."""
    for name in names:
        if name == preferred or name.startswith(f"{preferred}:"):
            return name
    gguf_lower = MEDITRON_GGUF_REF.lower()
    for name in names:
        if name.lower() == gguf_lower or "meditron3" in name.lower():
            return name
    for name in names:
        if "meditron" in name.lower():
            return name
    return None


def resolve_ollama_model(
    preferred: str = OLLAMA_MODEL,
    timeout_s: float = LLM_PROBE_TIMEOUT_S,
) -> str:
    names = list_ollama_models(timeout_s=timeout_s)
    if names:
        found = find_installed_meditron_model(names, preferred)
        if found:
            return found
    return preferred


def ollama_reachable(timeout_s: float = LLM_PROBE_TIMEOUT_S) -> bool:
    """Whether the configured Ollama host answers."""
    return list_ollama_models(timeout_s=timeout_s) is not None


def resolve_active_backend(timeout_s: float = LLM_PROBE_TIMEOUT_S) -> str:
    """Resolve concrete backend ('ollama' or 'huggingface') for the current request."""
    pref = get_llm_provider()
    if pref == "huggingface":
        return "huggingface"
    if pref == "ollama":
        return "ollama"
    # auto: prefer local Ollama when a Meditron model is installed; fall back to HF if token exists.
    names = list_ollama_models(timeout_s=timeout_s)
    if names is not None and find_installed_meditron_model(names) is not None:
        return "ollama"
    if get_hf_token():
        return "huggingface"
    return "ollama"


def active_provider_label() -> str:
    if resolve_active_backend() == "huggingface":
        return f"{get_hf_llm_model()} via Hugging Face"
    return f"{resolve_ollama_model()} via Ollama"


def is_available(timeout_s: float = LLM_PROBE_TIMEOUT_S) -> bool:
    """Whether the active generation backend can serve a completion."""
    backend = resolve_active_backend(timeout_s=timeout_s)
    if backend == "huggingface":
        return bool(get_hf_token())
    names = list_ollama_models(timeout_s=timeout_s)
    return names is not None and find_installed_meditron_model(names) is not None


def _chat_huggingface(
    messages: list[dict[str, str]],
    *,
    temperature: float,
    seed: int,
    num_predict: int,
    json_schema: dict[str, Any] | None,
    timeout_s: float,
) -> str:
    token = get_hf_token()
    if not token:
        raise OllamaUnavailable(
            "Hugging Face API token is not configured. Add a token in Settings → System or switch to Ollama."
        )

    base_url = get_hf_llm_base_url()
    model_id = get_hf_llm_model()
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": num_predict,
        "seed": seed,
    }
    if json_schema is not None:
        payload["response_format"] = {"type": "json_object"}

    try:
        with httpx.Client(timeout=httpx.Timeout(timeout_s, connect=5.0)) as client:
            response = client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
            )
            if response.status_code in (401, 402, 403):
                raise OllamaUnavailable(
                    f"Hugging Face Inference rejected the request (HTTP {response.status_code}). "
                    "Verify your HF token has Inference Providers credits enabled, or use local Ollama."
                )
            response.raise_for_status()
            body = response.json()
    except OllamaUnavailable:
        raise
    except httpx.TimeoutException as e:
        raise OllamaTimeout(f"Hugging Face generation exceeded {timeout_s}s: {e}") from e
    except httpx.HTTPError as e:
        raise OllamaUnavailable(f"Hugging Face Inference unreachable: {e}") from e

    choices = body.get("choices") or []
    if not choices:
        return ""
    return str((choices[0].get("message") or {}).get("content", ""))


def chat(
    messages: list[dict[str, str]],
    *,
    temperature: float,
    seed: int = GEN_SEED,
    num_ctx: int = OLLAMA_NUM_CTX,
    num_predict: int = OLLAMA_NUM_PREDICT,
    json_schema: dict[str, Any] | None = None,
    timeout_s: float = OLLAMA_TIMEOUT_S,
    model: str = OLLAMA_MODEL,
) -> str:
    """Generate one completion via Ollama or Hugging Face and return its raw text."""
    if resolve_active_backend() == "huggingface":
        return _chat_huggingface(
            messages,
            temperature=temperature,
            seed=seed,
            num_predict=num_predict,
            json_schema=json_schema,
            timeout_s=timeout_s,
        )

    effective_model = resolve_ollama_model(model) if model == OLLAMA_MODEL else model
    payload: dict[str, Any] = {
        "model": effective_model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "repeat_penalty": 1.15,
            "stop": MEDITRON_STOP_TOKENS,
        },
    }
    if json_schema is not None:
        payload["format"] = json_schema

    try:
        with httpx.Client(timeout=_timeout(timeout_s)) as client:
            response = client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
            response.raise_for_status()
            body = response.json()
    except httpx.TimeoutException as e:
        raise OllamaTimeout(f"generation exceeded {timeout_s}s: {e}") from e
    except httpx.HTTPError as e:
        raise OllamaUnavailable(f"{OLLAMA_BASE_URL} unreachable: {e}") from e

    message = body.get("message") or {}
    return str(message.get("content", ""))
