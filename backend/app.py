"""
KneeXpert backbone API — X-ray ensemble + Grad-CAM, MRI MACS-Net + DeiT-S.

Run from this directory:
  uvicorn app:app --host 0.0.0.0 --port 9000 --reload
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Ensure backend/.env is loaded before configuring endpoints or services
load_dotenv(Path(__file__).resolve().parent / ".env")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from mri.config import LABEL_SUMMARY_PATH, SAMPLE_MRI_PATH
from xray.ensemble import predict_xray
from mri.label_summary import parse_label_summary
from mri.pipeline import mri_models_available, predict_mri
from xray import DEFAULT_ENSEMBLE_MODELS, MODELS_CONFIG, ModelLoader, all_available_model_ids
from shared.model_store import get_hf_repo, get_model_source
from feedback_engine import generate_feedback
from model_profiler import get_all_flops, get_model_flops_for_response
from orchestrator import FusionRequest, FusionResult, fuse
from rag.schemas import FeedbackGenerateRequest, FeedbackGenerateResponse
from rag.service import CorpusNotIndexed, generate_clinical_note
from rag.status import rag_health

app = FastAPI(title="KneeXpert Backbone API", version="1.0.0")

cors_origins_env = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:8080,http://127.0.0.1:8080,http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173",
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
        "default_ensemble": DEFAULT_ENSEMBLE_MODELS,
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
    model_names: str = Form(default="all"),
):
    """Single-image X-ray prediction for KneeXpert diagnostics workspace."""
    try:
        raw = model_names.strip().lower()
        if raw in ("", "all", "*"):
            selected = all_available_model_ids()
        else:
            selected = [m.strip() for m in model_names.split(",") if m.strip()]
        if not selected:
            selected = all_available_model_ids()
        for m in selected:
            if m not in MODELS_CONFIG:
                raise HTTPException(status_code=400, detail=f"Unknown model: {m}")
            if m not in _loader.list_available():
                raise HTTPException(status_code=503, detail=f"Model weights missing: {m}")

        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Empty file.")

        result = predict_xray(contents, filename=file.filename or "scan.jpg", model_names=selected)

        # Inject structured feedback
        result["feedback"] = generate_feedback(
            grade=result.get("grade", 0),
            modality="xray",
            confidence=result.get("confidence", 0),
        )

        # Inject model FLOPs
        result["model_flops"] = get_model_flops_for_response(result.get("models_used", selected))

        return JSONResponse(content=result)
    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}") from e


@app.post("/api/mri/predict")
async def predict_mri_single(
    file: UploadFile = File(...),
    threshold: float | None = Form(default=None),
):
    """Single-volume MRI prediction: MACS-Net artifact removal → DeiT-S 2.5D classification."""
    try:
        mri_status = mri_models_available()
        if not all(mri_status.values()):
            missing = [k for k, ok in mri_status.items() if not ok]
            raise HTTPException(
                status_code=503,
                detail=f"MRI model weights missing: {', '.join(missing)}. Place checkpoints in backbone/mri/models/.",
            )

        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Empty file.")

        kwargs = {"threshold": threshold} if threshold is not None else {}
        result = predict_mri(file_bytes=contents, filename=file.filename or "scan.nii.gz", **kwargs)

        # Inject structured feedback from MRI predictions
        positive_names = [
            d["name"] for d in result.get("multilabel_predictions", []) if d.get("predicted")
        ]
        result["feedback"] = generate_feedback(
            grade=result.get("grade", 0),
            modality="mri",
            confidence=result.get("confidence", 0),
            positive_labels=positive_names,
        )

        # Inject model compute cost — slice count drives the study-level total
        result["model_flops"] = get_model_flops_for_response(
            result.get("models_used", []),
            sampled_slices=result.get("slices_processed"),
        )

        return JSONResponse(content=result)
    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"MRI prediction error: {e}") from e


@app.post("/api/mri/predict/sample")
async def predict_mri_sample(threshold: float | None = Form(default=None)):
    """Run MRI pipeline on the pre-loaded sample volume in the backbone folder (no upload)."""
    try:
        if not SAMPLE_MRI_PATH.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Sample MRI not found: {SAMPLE_MRI_PATH.name}. Place it in backbone/data/samples/.",
            )
        mri_status = mri_models_available()
        if not all(mri_status.values()):
            missing = [k for k, ok in mri_status.items() if not ok]
            raise HTTPException(status_code=503, detail=f"MRI model weights missing: {', '.join(missing)}")

        kwargs = {"threshold": threshold} if threshold is not None else {}
        result = predict_mri(file_path=str(SAMPLE_MRI_PATH), filename=SAMPLE_MRI_PATH.name, **kwargs)
        result["sample_mode"] = True

        # Inject structured feedback from MRI predictions
        positive_names = [
            d["name"] for d in result.get("multilabel_predictions", []) if d.get("predicted")
        ]
        result["feedback"] = generate_feedback(
            grade=result.get("grade", 0),
            modality="mri",
            confidence=result.get("confidence", 0),
            positive_labels=positive_names,
        )

        # Inject model compute cost — slice count drives the study-level total
        result["model_flops"] = get_model_flops_for_response(
            result.get("models_used", []),
            sampled_slices=result.get("slices_processed"),
        )

        return JSONResponse(content=result)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"MRI sample prediction error: {e}") from e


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


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "9000"))
    uvicorn.run(app, host=host, port=port)
