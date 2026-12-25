"""
KneeXpert backbone API — X-ray ensemble + Grad-CAM, MRI MACS-Net + DeiT-S.

Run from this directory:
  uvicorn app:app --host 0.0.0.0 --port 9000 --reload
"""

import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure backend/.env is loaded before configuring endpoints or services
load_dotenv(Path(__file__).resolve().parent / ".env")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from mri.config import LABEL_SUMMARY_PATH, SAMPLE_MRI_PATH
from xray.ensemble import predict_xray
from mri.label_summary import parse_label_summary
from mri.pipeline import mri_models_available, predict_mri
from xray import DEFAULT_ENSEMBLE_MODELS, MODELS_CONFIG, ModelLoader, all_available_model_ids
from xray.loader import discover_models, get_default_xray_models
from shared.local_db import list_patients, sync_patients, upsert_patient
from shared.model_store import (
    get_download_status,
    get_hf_repo,
    get_model_source,
    local_download_inventory,
    set_model_source,
    start_local_download,
)
from feedback_engine import generate_feedback
from model_profiler import get_all_flops, get_model_flops_for_response
from orchestrator import FusionRequest, FusionResult, fuse
from rag.ollama_client import (
    get_hf_llm_model,
    get_hf_token,
    get_llm_provider,
    get_ollama_setup_status,
    set_hf_llm_model,
    set_hf_token,
    set_llm_provider,
    start_ollama_setup,
)
from rag.schemas import FeedbackGenerateRequest, FeedbackGenerateResponse
from rag.service import CorpusNotIndexed, generate_clinical_note
from rag.status import invalidate_probe_cache, probe_llm, rag_health

app = FastAPI(title="KneeXpert Backbone API", version="1.0.0")

cors_origins_env = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:9000,http://127.0.0.1:9000,http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173",
)
allow_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
# Under CORS spec, allow_credentials cannot be True when allow_origins is ["*"]
allow_credentials = "*" not in allow_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

_loader = ModelLoader()
VALID_MODELS = set(_loader.list_available())


@app.get("/health")
async def health_check():
    mri_status = mri_models_available()
    catalog = _loader.model_catalog()
    flops_data = get_all_flops()

    # Enrich model catalog with compute cost (both MAC and FLOP conventions)
    for entry in catalog:
        model_id = entry["id"]
        if model_id in flops_data.get("xray_models", {}):
            entry["gmacs"] = flops_data["xray_models"][model_id]["gmacs"]
            entry["gflops"] = flops_data["xray_models"][model_id]["gflops"]
            entry["params_m"] = flops_data["xray_models"][model_id]["params_m"]

    return {
        "status": "healthy",
        "service": "kneexpert-backbone",
        "model_source": get_model_source(),
        "hf_model_repo": get_hf_repo(),
        "xray_models_available": _loader.list_available(),
        "model_catalog": catalog,
        "default_ensemble": get_default_xray_models(),
        "mri_models_available": mri_status,
        "mri_pipeline_ready": all(mri_status.values()),
        "mri_sample_available": SAMPLE_MRI_PATH.is_file(),
        "mri_sample_filename": SAMPLE_MRI_PATH.name if SAMPLE_MRI_PATH.is_file() else None,
        "mri_label_summary_available": LABEL_SUMMARY_PATH.is_file(),
        "model_flops": flops_data,
        # Clinical-note layer. The LLM probe is async with a short timeout and a
        # TTL cache so a powered-off generation host cannot stall this endpoint.
        **await rag_health(),
    }


class ModelConfigUpdate(BaseModel):
    model_source: str
    download_missing: bool = False


class ModelDownloadRequest(BaseModel):
    filenames: list[str] | None = None


class PatientSyncRequest(BaseModel):
    patients: list[dict]


class LlmConfigUpdate(BaseModel):
    llm_provider: str | None = None
    hf_llm_model: str | None = None
    hf_token: str | None = None


@app.get("/api/llm/config")
async def get_llm_config():
    probe = await probe_llm(force=True)
    return {
        "llm_provider": get_llm_provider(),
        "active_provider": probe.get("provider"),
        "hf_llm_model": get_hf_llm_model(),
        "hf_token_configured": bool(get_hf_token()),
        "available": probe.get("available", False),
        "model_present": probe.get("model_present", False),
        "error": probe.get("error"),
        "setup": get_ollama_setup_status(),
    }


@app.post("/api/llm/config")
async def update_llm_config(payload: LlmConfigUpdate):
    try:
        if payload.llm_provider is not None:
            set_llm_provider(payload.llm_provider)
        if payload.hf_llm_model is not None:
            set_hf_llm_model(payload.hf_llm_model)
        if payload.hf_token is not None:
            set_hf_token(payload.hf_token)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    invalidate_probe_cache()
    probe = await probe_llm(force=True)
    return {
        "llm_provider": get_llm_provider(),
        "active_provider": probe.get("provider"),
        "hf_llm_model": get_hf_llm_model(),
        "hf_token_configured": bool(get_hf_token()),
        "available": probe.get("available", False),
        "model_present": probe.get("model_present", False),
        "error": probe.get("error"),
        "setup": get_ollama_setup_status(),
    }


@app.post("/api/llm/install")
async def install_local_llm():
    state = start_ollama_setup()
    return {"setup": state}


@app.get("/api/llm/install/status")
async def local_llm_install_status():
    state = get_ollama_setup_status()
    if not state.get("running"):
        invalidate_probe_cache()
    probe = await probe_llm(force=not state.get("running"))
    return {
        "setup": state,
        "available": probe.get("available", False),
        "model_present": probe.get("model_present", False),
        "error": probe.get("error"),
    }


@app.get("/api/models/config")
async def get_models_config():
    return {
        "model_source": get_model_source(),
        "hf_model_repo": get_hf_repo(),
        "download": get_download_status(),
        "inventory": local_download_inventory(),
    }


@app.post("/api/models/config")
async def update_models_config(payload: ModelConfigUpdate):
    try:
        source = set_model_source(payload.model_source)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    download_state = get_download_status()
    if payload.download_missing:
        download_state = start_local_download()

    MODELS_CONFIG.clear()
    MODELS_CONFIG.update(discover_models())
    return {
        "model_source": source,
        "hf_model_repo": get_hf_repo(),
        "download": download_state,
        "inventory": local_download_inventory(),
    }


@app.post("/api/models/download")
async def download_models_locally(payload: ModelDownloadRequest | None = None):
    state = start_local_download(payload.filenames if payload else None)
    return {"download": state, "inventory": local_download_inventory()}


@app.get("/api/models/download/status")
async def model_download_status():
    state = get_download_status()
    if not state.get("running"):
        MODELS_CONFIG.clear()
        MODELS_CONFIG.update(discover_models())
    return {"download": state, "inventory": local_download_inventory()}


@app.get("/api/patients")
async def get_patients_db():
    return {"patients": list_patients()}


@app.post("/api/patients/sync")
async def sync_patients_db(payload: PatientSyncRequest):
    return {"patients": sync_patients(payload.patients)}


@app.put("/api/patients/{patient_id}")
async def put_patient_db(patient_id: str, patient: dict):
    patient["id"] = patient_id
    return {"patient": upsert_patient(patient)}


@app.post("/api/feedback/generate", response_model=FeedbackGenerateResponse)
def generate_feedback_note(payload: FeedbackGenerateRequest) -> JSONResponse:
    """Generate a RAG-grounded clinical note for one diagnostic result.

    Deliberately ``def`` and not ``async def``. Every other route here is async
    and finishes in seconds; this one blocks for tens of seconds on generation
    and entailment scoring. A plain ``def`` makes FastAPI run it in the
    threadpool, so ``/health`` and in-flight predictions stay responsive.

    Status codes split by *who has to fix it*:

    * **503** — a deployment fault an operator must act on (no retrieval index).
    * **200 with ``clinical_note: null`` and a ``fallback_reason``** — a runtime
      condition the UI has to render: the generation host is unreachable, it
      timed out, the note could not be grounded, or its output would not parse.
      Returning 503 for these would force the frontend to guess which happened.
    """
    try:
        result = generate_clinical_note(payload)
        return JSONResponse(content=result.model_dump())
    except HTTPException:
        raise
    except CorpusNotIndexed as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Clinical note generation error: {e}"
        ) from e


@app.post("/api/fusion", response_model=FusionResult)
async def fuse_studies(payload: FusionRequest) -> JSONResponse:
    """Combine per-modality grades into one, confidence-weighted.

    The one place X-ray and MRI results are fused; see ``orchestrator`` for why
    the MRI grade and the weights both carry caveats.
    """
    try:
        return JSONResponse(content=fuse(payload.studies).model_dump())
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fusion error: {e}") from e


@app.get("/api/mri/categories")
async def mri_categories():
    categories, _ = parse_label_summary()
    if not categories:
        raise HTTPException(status_code=404, detail="scan_label_summary.txt not found in backbone/data/")
    return {"categories": categories, "source": "data/scan_label_summary.txt"}


@app.post("/api/xray/predict")
async def predict_xray_single(
    file: UploadFile = File(...),
    model_names: str = Form(default="default"),
):
    """Single-image X-ray prediction for KneeXpert diagnostics workspace."""
    try:
        available = all_available_model_ids()
        if not available:
            raise HTTPException(
                status_code=503,
                detail="No X-ray models are ready. Open Settings → System to download models locally or switch to Hugging Face.",
            )

        raw = model_names.strip().lower()
        if raw in ("", "default"):
            selected = get_default_xray_models()
        elif raw in ("all", "*"):
            selected = available
        else:
            selected = [m.strip() for m in model_names.split(",") if m.strip()]
        if not selected:
            selected = get_default_xray_models()

        missing_req = [m for m in selected if m not in available]
        selected = [m for m in selected if m in available]
        if not selected:
            raise HTTPException(
                status_code=503,
                detail="The selected X-ray models are not available. Open Settings → System to download them or switch to Hugging Face.",
            )

        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="The uploaded image file is empty. Please choose a valid X-ray image.")

        # Run blocking model download + PyTorch inference in a worker thread so /health never freezes.
        result = await asyncio.to_thread(
            predict_xray, contents, file.filename or "scan.jpg", selected
        )

        if missing_req:
            existing_failed = result.get("failed_models", [])
            result["failed_models"] = existing_failed + [
                {"model_id": m, "display_name": m} for m in missing_req
            ]

        result["feedback"] = generate_feedback(
            grade=result.get("grade", 0),
            modality="xray",
            confidence=result.get("confidence", 0),
        )
        result["model_flops"] = get_model_flops_for_response(result.get("models_used", selected))
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except (FileNotFoundError, RuntimeError) as e:
        print(f"[xray] prediction unavailable: {e}")
        raise HTTPException(
            status_code=503,
            detail="Unable to load X-ray models for diagnosis. Check your internet connection or download models locally in Settings → System.",
        ) from e
    except Exception as e:
        print(f"[xray] unexpected error: {e}")
        raise HTTPException(
            status_code=500,
            detail="X-ray analysis could not be completed. Please verify the uploaded image and try again.",
        ) from e


@app.post("/api/mri/predict")
async def predict_mri_single(
    file: UploadFile = File(...),
    threshold: float | None = Form(default=None),
):
    """Single-volume MRI prediction: MACS-Net artifact removal → DeiT-S 2.5D classification."""
    try:
        mri_status = mri_models_available()
        if not all(mri_status.values()):
            raise HTTPException(
                status_code=503,
                detail="MRI models are not installed yet. Open Settings → System to download MACS-Net and DeiT-Small, or switch to Hugging Face.",
            )

        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="The uploaded MRI file is empty. Please choose a valid .nii or .nii.gz volume.")

        kwargs = {"threshold": threshold} if threshold is not None else {}
        result = await asyncio.to_thread(
            predict_mri, contents, None, file.filename or "scan.nii.gz", **kwargs
        )

        positive_names = [
            d["name"] for d in result.get("multilabel_predictions", []) if d.get("predicted")
        ]
        result["feedback"] = generate_feedback(
            grade=result.get("grade", 0),
            modality="mri",
            confidence=result.get("confidence", 0),
            positive_labels=positive_names,
        )
        result["model_flops"] = get_model_flops_for_response(
            result.get("models_used", []),
            sampled_slices=result.get("slices_processed"),
        )
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except FileNotFoundError as e:
        print(f"[mri] missing checkpoint: {e}")
        raise HTTPException(
            status_code=503,
            detail="MRI models could not be loaded. Check your internet connection or download MRI models locally in Settings → System.",
        ) from e
    except ValueError as e:
        print(f"[mri] invalid volume: {e}")
        raise HTTPException(
            status_code=400,
            detail="The uploaded file could not be read as a valid 3D knee MRI volume (.nii or .nii.gz).",
        ) from e
    except Exception as e:
        print(f"[mri] unexpected error: {e}")
        raise HTTPException(
            status_code=500,
            detail="MRI analysis could not be completed. Check your connection or local MRI models and try again.",
        ) from e


@app.post("/api/mri/predict/sample")
async def predict_mri_sample(threshold: float | None = Form(default=None)):
    """Run MRI pipeline on the pre-loaded sample volume in the backbone folder (no upload)."""
    try:
        if not SAMPLE_MRI_PATH.is_file():
            raise HTTPException(
                status_code=404,
                detail="No sample MRI volume is stored locally. Please upload an MRI file (.nii.gz) instead.",
            )
        mri_status = mri_models_available()
        if not all(mri_status.values()):
            raise HTTPException(
                status_code=503,
                detail="MRI models are not installed yet. Open Settings → System to download them or switch to Hugging Face.",
            )

        kwargs = {"threshold": threshold} if threshold is not None else {}
        result = await asyncio.to_thread(
            predict_mri, None, str(SAMPLE_MRI_PATH), SAMPLE_MRI_PATH.name, **kwargs
        )
        result["sample_mode"] = True

        positive_names = [
            d["name"] for d in result.get("multilabel_predictions", []) if d.get("predicted")
        ]
        result["feedback"] = generate_feedback(
            grade=result.get("grade", 0),
            modality="mri",
            confidence=result.get("confidence", 0),
            positive_labels=positive_names,
        )
        result["model_flops"] = get_model_flops_for_response(
            result.get("models_used", []),
            sampled_slices=result.get("slices_processed"),
        )
        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception as e:
        print(f"[mri] sample error: {e}")
        raise HTTPException(
            status_code=500,
            detail="Sample MRI analysis could not be completed. Please try again.",
        ) from e


@app.post("/predict")
async def predict_batch(
    files: list[UploadFile] = File(...),
    model_names: str = Form(...),
):
    """Batch predict (compatible with model-training demo UI)."""
    try:
        selected = [m.strip() for m in model_names.split(",") if m.strip()]
        if not selected:
            raise HTTPException(status_code=400, detail="No models selected.")

        batch_results = []
        for file in files:
            contents = await file.read()
            if not contents:
                continue
            try:
                r = predict_xray(contents, filename=file.filename or "scan.jpg", model_names=selected)
                r["feedback"] = generate_feedback(
                    grade=r.get("grade", 0),
                    modality="xray",
                    confidence=r.get("confidence", 0),
                )
                r["model_flops"] = get_model_flops_for_response(r.get("models_used", selected))
                batch_results.append(r)
            except Exception:
                continue

        if not batch_results:
            raise HTTPException(status_code=400, detail="No valid images processed.")
        return JSONResponse(content={"results": batch_results})
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


# ── Single-process desktop mode: serve prebuilt frontend/dist if present ──────
_FRONTEND_DIST = (Path(__file__).resolve().parent.parent / "frontend" / "dist").resolve()
if _FRONTEND_DIST.is_dir() and (_FRONTEND_DIST / "index.html").is_file():
    _ASSETS_DIR = _FRONTEND_DIST / "assets"
    if _ASSETS_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=_ASSETS_DIR), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path in ("health", "predict", "docs", "openapi.json", "redoc"):
            raise HTTPException(status_code=404, detail="Not found")
        if full_path:
            candidate = (_FRONTEND_DIST / full_path).resolve()
            if candidate.is_file() and _FRONTEND_DIST in candidate.parents:
                return FileResponse(candidate)
        return FileResponse(_FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "9000"))
    uvicorn.run(app, host=host, port=port)
