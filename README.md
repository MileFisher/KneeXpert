# KneeXpert

Knee osteoarthritis diagnostics platform combining a **FastAPI ML backend** (X-ray KL-grade ensemble + Grad-CAM, MRI MACS-Net + DeiT-S pipeline, fusion orchestrator, and RAG-grounded clinical notes) with a **Vite + React + TypeScript** clinical UI.

---

## Repository Structure

```text
KneeXpert/
├── backend/
│   ├── app.py                     # FastAPI entry point & REST endpoints
│   ├── orchestrator.py            # Confidence-weighted X-ray + MRI fusion
│   ├── feedback_engine.py         # Structured grade feedback
│   ├── model_profiler.py          # GMACs / GFLOPs / param count profiler
│   ├── requirements.txt           # Core backend dependencies
│   ├── requirements-trulens.txt   # Optional TruLens guardrail dependencies
│   ├── .env.example               # Backend environment template
│   ├── Dockerfile
│   ├── shared/
│   │   ├── clinical_feedback.py
│   │   └── model_store.py         # Local vs Hugging Face model resolution
│   ├── xray/
│   │   ├── loader.py              # Dynamic X-ray model catalog & loader
│   │   ├── ensemble.py            # Ensemble softmax inference
│   │   ├── gradcam.py             # Grad-CAM visualization
│   │   └── models/                # Optional local .pth/.safetensors (gitignored)
│   ├── mri/
│   │   ├── config.py              # MRI paths & hyperparameters
│   │   ├── macs_net.py            # Swin-UNETR artifact removal
│   │   ├── deit_classifier.py     # DeiT-Small multi-label classifier
│   │   ├── pipeline.py            # 3D volume → slices → MACS-Net → DeiT-S
│   │   ├── gradcam.py
│   │   └── models/                # Optional local .pth checkpoints (gitignored)
│   ├── rag/                       # Qdrant retrieval, NLI gate, Ollama client, corpus
│   ├── data/
│   │   ├── scan_label_summary.txt # SKM-TEA label categories
│   │   └── samples/
│   │       ├── xray/              # Optional sample X-ray images (gitignored)
│   │       └── mri/               # Optional sample .nii.gz volumes (gitignored)
│   ├── notebooks/
│   │   └── mri_pipeline.ipynb
│   └── tests/
├── frontend/
│   ├── src/
│   │   ├── pages/                 # Dashboard, Patients, Diagnostics, Reports, Notifications, Admin
│   │   ├── components/            # Shared UI, sidebar, diagnostics panels
│   │   ├── context/PatientContext.tsx
│   │   ├── data/
│   │   │   ├── patients.ts        # Types + re-export of generated mockPatients.json
│   │   │   └── mockPatients.json  # 24 dynamic seed patients
│   │   └── lib/                   # API client, dashboard metrics, notifications, PDF, audit
│   ├── scripts/
│   │   └── generate-mock-patients.mjs  # Seed & validate mock patient data
│   ├── .env.example
│   ├── Dockerfile
│   └── package.json
├── scripts/
│   ├── start-desktop.sh / stop-desktop.sh     # macOS & Linux launchers
│   ├── start-desktop.bat / stop-desktop.bat   # Windows launchers
│   └── upload_models_hf.sh                    # Upload local checkpoints to Hugging Face
├── docker-compose.yml             # Runs ollama + backend (9000) + frontend (8080)
└── README.md
```

---

## Quick Start — Desktop App via Docker (Recommended)

Works identically on **macOS, Linux, and Windows** with zero local Python/Node setup bugs.

### 1. Unzip & open the project folder
Extract `KneeXpert.zip` and navigate into the `KneeXpert/` directory.

### 2. Install & start Docker
- **macOS / Windows**: Install and launch **Docker Desktop**.
- **Linux**: Install Docker Engine + Compose plugin and ensure the daemon is running (`sudo systemctl start docker`).

### 3. Launch KneeXpert (Desktop App or Localhost Website)
- **macOS / Linux**:
  ```bash
  chmod +x scripts/start-desktop.sh scripts/stop-desktop.sh
  ./scripts/start-desktop.sh
  ```
- **Windows**:
  Double-click `scripts\start-desktop.bat` (or run `scripts\start-desktop.bat` from Command Prompt / PowerShell).

When launched, the script asks you to choose:
1. **Desktop App** — opens KneeXpert in a standalone app window (Chrome/Edge/Chromium/Brave `--app` mode).
2. **Localhost Website** — opens `http://localhost:8080` in your default browser.

You can also skip the prompt with flags: `--desktop`, `--web`, and `--rebuild` (e.g., `./scripts/start-desktop.sh --web`).

### 4. Verify & stop
- API health check: `http://localhost:9000/health` (shows `model_source`, available X-ray/MRI models, and RAG/Ollama status)
- UI: `http://localhost:8080`
- Stop containers: `./scripts/stop-desktop.sh` (macOS/Linux) or `scripts\stop-desktop.bat` (Windows).

> **Note:** Everything starts and initializes from this single command. On first launch, the script automatically pulls and registers the local AI model (`meditron3-8b`, ~4.9 GB, cached in `ollama_data`), builds the RAG vector index if missing, and waits until the local AI, backend, and UI are all ready before opening the app. X-ray and MRI checkpoints are downloaded on demand from Hugging Face and cached in `hf_cache`.

---

## Model Storage Options (`MODEL_SOURCE`)

All 15 checkpoints (13 X-ray + 2 MRI) are hosted publicly at:
**https://huggingface.co/qchau/kneexpert-models**

| `MODEL_SOURCE` | Behavior | Best for |
| --- | --- | --- |
| `auto` *(default)* | Uses local weights if present; otherwise downloads & caches from Hugging Face | General use & submitted zips |
| `huggingface` | Always resolves & caches weights from Hugging Face | Saving local disk space |
| `local` | Reads only from `backend/xray/models/` and `backend/mri/models/` | Offline environments |

Configure via `backend/.env` or shell environment:

```bash
# Docker example (force Hugging Face only)
MODEL_SOURCE=huggingface docker compose up -d
```

---

## Manual Local Setup (Without Docker)

### 1. Backend (FastAPI, Python 3.11+)
```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Adjust MODEL_SOURCE / OLLAMA_BASE_URL if needed
uvicorn app:app --host 0.0.0.0 --port 9000 --reload
```

Optional — **RAG clinical notes**:
- Rebuild vector index: `python -m rag.ingest`
- Run generation with Ollama:
  ```bash
  ollama run hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M
  ollama create meditron3-8b -f rag/Modelfile.meditron3
  ```

### 2. Frontend (Vite + React, Node 18+)
```bash
cd frontend
npm install --legacy-peer-deps    # or: bun install
cp .env.example .env              # Sets VITE_BACKBONE_URL=http://localhost:9000
npm run seed:mock-data            # Optional: regenerate 24 dynamic mock patients
npm run dev                       # Serves on http://localhost:8080
```

> `--legacy-peer-deps` is required because `@vitejs/plugin-react-swc` declares a peer range of Vite ≤7 while the project uses Vite 8. `bun install` does not need the flag.

---

## Mock Data & Sample Scans

- **Patient records**: 24 seeded patients (KL grades 0–4, pending, overrides, fusion results, and signed clinical notes) live in `frontend/src/data/mockPatients.json`. Regenerate with today's dates or validate schema:
  ```bash
  cd frontend
  npm run seed:mock-data
  node scripts/generate-mock-patients.mjs --check
  ```
- **Local sample imaging** (optional, gitignored):
  - X-ray images → `backend/data/samples/xray/`
  - MRI volumes (`.nii.gz`) → `backend/data/samples/mri/` (or set `MRI_SAMPLE_FILENAME` in `backend/.env` for `/api/mri/predict/sample`).

---

## Backend API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, `model_source`, available X-ray/MRI models, FLOPs, RAG status |
| `POST` | `/api/xray/predict` | Single X-ray image (`file`, optional `model_names`) |
| `POST` | `/api/mri/predict` | Single MRI volume (`file`, optional `threshold`) |
| `POST` | `/api/mri/predict/sample` | Dev sample MRI volume (`MRI_SAMPLE_FILENAME`) |
| `GET` | `/api/mri/categories` | MRI multi-label category list |
| `POST` | `/api/fusion` | Confidence-weighted X-ray + MRI grade fusion |
| `POST` | `/api/feedback/generate` | RAG-grounded clinical note generation |
| `POST` | `/predict` | Batch X-ray images (`files`, `model_names`) |
