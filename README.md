# KneeXpert

Knee osteoarthritis diagnostics platform combining a **FastAPI ML backend** (X-ray KL-grade ensemble + Grad-CAM, MRI MACS-Net + DeiT-S pipeline, fusion orchestrator, local SQLite storage, and RAG-grounded clinical notes) with a **Vite + React + TypeScript** clinical UI.

---

## Repository Structure

```text
KneeXpert/
├── application/                           # Ready-to-use multi-platform desktop apps
│   ├── macos/
│   │   ├── KneeXpert.app                  # Double-click macOS desktop app
│   │   └── Stop-KneeXpert.command
│   ├── windows/
│   │   ├── KneeXpert.bat                  # Double-click Windows desktop app
│   │   └── Stop-KneeXpert.bat
│   ├── linux/
│   │   ├── KneeXpert.sh                   # Linux desktop launcher
│   │   ├── KneeXpert.desktop              # FreeDesktop shortcut
│   │   └── Stop-KneeXpert.sh
│   └── README.md
├── backend/
│   ├── app.py                             # FastAPI entry point & REST endpoints
│   ├── orchestrator.py                    # Confidence-weighted X-ray + MRI fusion
│   ├── feedback_engine.py                 # Structured grade feedback
│   ├── model_profiler.py                  # GMACs / GFLOPs / param count profiler
│   ├── requirements.txt                   # Core backend dependencies
│   ├── requirements-trulens.txt           # Optional TruLens guardrail dependencies
│   ├── .env.example                       # Backend environment template
│   ├── Dockerfile
│   ├── shared/
│   │   ├── clinical_feedback.py
│   │   ├── local_db.py                    # SQLite persistence (patients + settings)
│   │   └── model_store.py                 # Hugging Face / local resolution & downloader
│   ├── xray/                              # X-ray ensemble, Grad-CAM, optional local weights
│   ├── mri/                               # MACS-Net + DeiT-S pipeline, optional local weights
│   ├── rag/                               # Qdrant vector store, NLI gate, Ollama client, corpus
│   ├── data/
│   │   ├── scan_label_summary.txt         # SKM-TEA label categories
│   │   └── samples/                       # Optional local sample X-rays & MRI volumes
│   ├── notebooks/
│   │   └── mri_pipeline.ipynb
│   └── tests/
├── frontend/
│   ├── src/
│   │   ├── pages/                         # Dashboard, Patients, Diagnostics, Reports, Notifications, Settings, Admin
│   │   ├── components/
│   │   ├── context/PatientContext.tsx     # Synced with backend SQLite + localStorage fallback
│   │   ├── data/
│   │   │   ├── patients.ts
│   │   │   └── mockPatients.json          # 24 dynamic seed patients
│   │   └── lib/                           # API client, appMode, dashboard metrics, notifications, PDF, audit
│   ├── scripts/
│   │   └── generate-mock-patients.mjs
│   ├── .env.example
│   ├── Dockerfile
│   └── package.json
├── scripts/
│   ├── setup.py / setup.sh / setup.bat        # Interactive CLI setup wizard (location, shortcuts, models, venv)
│   ├── start-desktop.sh / stop-desktop.sh     # Interactive Docker CLI launcher (macOS & Linux)
│   ├── start-desktop.bat / stop-desktop.bat   # Interactive Docker CLI launcher (Windows)
│   └── upload_models_hf.sh
├── test-data/                             # Ready-to-use sample scans for X-ray & MRI testing
│   ├── grade-0.png ... grade-4.png        # 5 sample knee X-rays covering KL Grades 0–4
│   └── Effusion.nii.gz                    # Sample 3D knee MRI volume (pre-loaded sample)
├── docker-compose.yml                     # Runs backend (9000), frontend (8080), optional ollama
└── README.md
```

---

## Quick Start — Desktop App (No Docker, Offline-Capable — Recommended)

Runs as a **single local Python process** serving both the prebuilt UI (`frontend/dist`) and FastAPI backend — **no Docker and no Node.js required**. Works on **macOS, Windows, and Linux**.

### 1. Interactive CLI Setup Wizard (Recommended)
Extract `KneeXpert.zip`, open a terminal inside the `KneeXpert/` folder, and run the interactive setup CLI (requires **Python 3.11+**):

- **macOS / Linux**:
  ```bash
  chmod +x scripts/setup.sh && ./scripts/setup.sh
  ```
- **Windows**:
  ```bat
  scripts\setup.bat
  ```

The interactive CLI walks you through 4 quick steps:
1. **App Location** — keep KneeXpert in the current folder, install into the recommended user app folder (`~/Applications/KneeXpert` on macOS, `%LOCALAPPDATA%\KneeXpert` on Windows, `~/.local/share/KneeXpert` on Linux), or pick any parent directory (a dedicated `KneeXpert/` folder is always created inside it). The chosen location is saved in `~/.kneexpert/app_path`.
2. **Launcher Shortcut** — optionally install `KneeXpert.app` into `~/Applications`, `/Applications`, or `~/Desktop` (macOS), create a Desktop/Start Menu shortcut (Windows), or add a Desktop/Application Menu entry (Linux).
3. **Default Model Source** — choose **Hugging Face** (default, lightweight on-demand) or **Local models** (offline).
4. **Local Python Environment** — optionally pre-create `backend/.venv` right away so subsequent launches open in ~2 seconds, then launch KneeXpert immediately.

> You can also pass flags for non-interactive setup, e.g. `./scripts/setup.sh --dir ~/Applications/KneeXpert --shortcut user_apps --model-source huggingface --yes`.

### 2. Direct Launch Without Running Setup (`application/`)
If you prefer to skip the setup CLI and open the app directly from the extracted folder:
- **macOS**: Double-click `application/macos/KneeXpert.app`
  *(If Gatekeeper warns on first open from a zip archive, right-click `KneeXpert.app` → **Open**, or run `xattr -dr com.apple.quarantine application/macos/KneeXpert.app`. If you move `KneeXpert.app` out of the folder manually, it will prompt you once to select your `KneeXpert` folder and remember it in `~/.kneexpert/app_path`.)*
- **Windows**: Double-click `application\windows\KneeXpert.bat`
- **Linux**: Run `./application/linux/KneeXpert.sh` (or double-click `application/linux/KneeXpert.desktop`)

The app starts the local server on `http://localhost:9000` and opens KneeXpert in a standalone desktop window (`http://localhost:9000/?mode=desktop`).

To use **100% offline (no Wi-Fi)**: open **Settings → System → Model Storage**, switch to **Local Models**, and select which X-ray/MRI checkpoints (or all) to install locally.

To stop: run `Stop-KneeXpert.command` (macOS), `Stop-KneeXpert.bat` (Windows), or `Stop-KneeXpert.sh` (Linux).

### Alternative: Docker / Interactive CLI Launcher (`scripts/`)
Prefer running in containers (or launching the Web version at `http://localhost:8080` / optional bundled Ollama `meditron3-8b`)? Start Docker Desktop and run:
- **macOS / Linux**: `chmod +x scripts/start-desktop.sh scripts/stop-desktop.sh && ./scripts/start-desktop.sh`
- **Windows**: `scripts\start-desktop.bat`

---

## How to Use the Application (Testing Guide)

All ready-to-use test images and 3D MRI data are bundled in the **`test-data/`** folder at the root of the project:

| Sample File (`test-data/`) | Modality | How to Test in Diagnostics | Expected Result |
| --- | --- | --- | --- |
| `grade-0.png` … `grade-4.png` | X-Ray (2D PNG) | **Diagnostics → X-Ray tab** → drag & drop or click to upload | Predicted **KL Grade 0–4**, confidence score, Grad-CAM heatmap, and per-model breakdown |
| `Effusion.nii.gz` | MRI (3D NIfTI volume) | **Diagnostics → MRI tab** → click **Use pre-loaded sample (Effusion.nii.gz)** (or upload the file directly) | MACS-Net artifact-free views (`Raw` / `Cleaned` / `Artifact` / `Grad-CAM`) + DeiT-S multi-label SKM-TEA findings |

### 1. Sign In or Start Immediately
- Launch KneeXpert via `KneeXpert.app` / `KneeXpert.bat` / `KneeXpert.sh` (opens `http://localhost:9000/?mode=desktop`).
- If prompted at the login screen, click the default demo clinician (**Dr. KneeXpert** · `kneexpert@kexp.com` / `doctor123`).

### 2. Test the X-Ray Pipeline (`test-data/grade-0.png` – `grade-4.png`)
1. Open **Diagnostics** from the sidebar and select any patient.
2. Stay on the **X-Ray** tab and upload any file from `test-data/` (`grade-0.png` through `grade-4.png`).
3. Click **Review & confirm input** → **Confirm & run analysis**.
   *(First run downloads the lightweight 3-model default X-ray ensemble from Hugging Face and caches it automatically.)*
4. Inspect the predicted **KL Grade (0–4)**, confidence gauge, **Grad-CAM heatmap** toggle, and per-model breakdown (click any row to compare model heatmaps).
5. Click **Agree** (or **Override** with clinical notes) to save the diagnosis and Grad-CAM overlays to the patient's report and update the **Dashboard** KPIs live.

### 3. Test the MRI Pipeline (`test-data/Effusion.nii.gz`)
1. In **Diagnostics**, switch to the **MRI** tab.
2. Click **Use pre-loaded sample (Effusion.nii.gz)** to run directly from `test-data/Effusion.nii.gz` without re-uploading, **or** upload `test-data/Effusion.nii.gz` manually.
3. Click **Review & confirm input** → **Confirm & run analysis**.
4. Inspect the **MACS-Net** artifact-free reconstruction views (`Raw` / `Cleaned` / `Artifact` / `Grad-CAM`), slice gallery, **DeiT-S** multi-label SKM-TEA findings, and mapped KL grade.

### 4. Install & Verify Meditron3-8B for Clinical Notes (Optional, Free & Local)
Clinical notes are grounded in the bundled literature corpus and generated locally using **Meditron3-8B** via **Ollama**. Because the model is ~4.9 GB, install it directly with Ollama and verify inside KneeXpert:

1. **Install Ollama** from the official download page: [https://ollama.com/download](https://ollama.com/download), then open the Ollama app (or run `ollama serve` so it listens on `http://localhost:11434`).
2. **Pull Meditron3-8B** from Hugging Face ([`mradermacher/Meditron3-8B-GGUF`](https://huggingface.co/mradermacher/Meditron3-8B-GGUF)) and register the KneeXpert clinical chat template from the root `KneeXpert/` folder:
   ```bash
   ollama pull hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M
   ollama create meditron3-8b -f backend/rag/Modelfile.meditron3
   ```
3. **Verify in terminal**:
   ```bash
   ollama list
   # Expected: meditron3-8b (or hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M)
   curl -s http://localhost:11434/api/tags
   ```
4. **Verify inside KneeXpert**:
   - In **Diagnostics** (the **Clinical Note AI** banner) or **Settings → System → Clinical Note AI**, click **Verify Meditron**.
   - Once detected, the badge turns green showing the active model name (`meditron3-8b`), and clinical note generation runs automatically.
   - *(Note: if you only ran `ollama pull hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M` or `ollama pull meditron` without `ollama create`, KneeXpert still auto-detects and uses your installed Meditron model; running `ollama create meditron3-8b -f backend/rag/Modelfile.meditron3` is still recommended for the exact Llama-3.1 stop tokens and 8192 context window.)*
   - **Manual fallback (no LLM required):** If Meditron is not installed or unreachable, click **Write manual feedback** inside the Clinical Interpretation panel to record your own clinical assessment and next steps directly into the patient's report and PDF export.

### 5. Switch to 100% Offline Local Models (Desktop Only)
1. Open **Settings → System → Model Storage** and switch from **Hugging Face** to **Local Models**.
2. Click **View Available Models**, select specific X-ray/MRI checkpoints (or **Select All Missing**), and click **Download** to monitor live installation progress.
3. Once installed, KneeXpert runs X-ray and MRI diagnoses completely offline with no Wi-Fi required.

### 6. Review Reports, Notifications & Export PDF
- Open **Reports** to filter saved diagnoses by KL grade, modality, or doctor override, inspect versioned Grad-CAM evidence, and export a structured clinical **PDF report**.
- Open **Notifications** from the sidebar to review pending cases, clinical alerts, and updates.

---

## Model Strategy: Desktop vs Web

All 15 checkpoints (13 X-ray + 2 MRI) are hosted publicly on Hugging Face (**`qchau/kneexpert-models`**) so the repository does not bundle ~3.7 GB of model weights.

| Version | Default Model Source | Switching to Local Models |
| --- | --- | --- |
| **Desktop App** (`application/` on `:9000` or `--desktop`) | **Hugging Face** (fast 3-model default X-ray ensemble ~200 MB, cached on demand) | Open **Settings → System → Model Storage** and select **Local Models**. Pick individual X-ray/MRI checkpoints (or **Select All Missing**) to download into `backend/xray/models/` and `backend/mri/models/` with a live installing progress bar, then run 100% offline. |
| **Web Version** (`http://localhost:8080`) | **Hugging Face (Persistent)** | Locked to Hugging Face in the UI so the web deployment remains persistent and lightweight. |

### Local Database (Desktop Persistence)
Patient records, confirmed diagnoses, Grad-CAM overlays, clinical notes, and runtime settings are persisted locally in **SQLite** (`backend/data/kneexpert.db`, mounted in Docker at `./backend/data:/app/data`), avoiding browser `localStorage` size limits while keeping zero external database servers to manage.

### Clinical Note AI (Free Local Meditron vs Hugging Face)
Clinical note generation defaults to **free local Ollama (`meditron3-8b`)** with live detection and verification inside both **Diagnostics** and **Settings → System → Clinical Note AI**:
- **Local Meditron (Free)** *(default)*: uses your local Ollama Meditron installation (100% free & offline; auto-detects `meditron3-8b`, `hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M`, or other installed Meditron builds). See **Step 4** above to install and click **Verify Meditron** to confirm.
- **Auto**: uses local Ollama when Meditron is detected, falling back to Hugging Face Inference if an HF token is configured.
- **Hugging Face**: calls `https://router.huggingface.co/v1/chat/completions` (defaults to `meta-llama/Llama-3.1-8B-Instruct`, editable in Settings; requires an HF token with Inference Providers credits enabled).

---

## Manual Local Setup (Without Docker)

### 1. Backend (FastAPI, Python 3.11+)
```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Defaults to MODEL_SOURCE=huggingface
uvicorn app:app --host 0.0.0.0 --port 9000 --reload
```

Optional — **RAG clinical notes**:
- Build vector index: `python -m rag.ingest`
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

## Mock Data & Test Data

- **Included test imaging (`test-data/`)**:
  - X-ray scans: `grade-0.png`, `grade-1.png`, `grade-2.png`, `grade-3.png`, `grade-4.png` (KL Grades 0–4)
  - 3D MRI volume: `Effusion.nii.gz` (original full-resolution volume, also wired to the one-click **Use pre-loaded sample** button)
- **Seeded patients**: 24 dynamic patient records (KL grades 0–4, pending cases, overrides, dual-modality fusion, and signed clinical notes) live in `frontend/src/data/mockPatients.json` and sync into SQLite on first launch. Regenerate or validate with:
  ```bash
  cd frontend
  npm run seed:mock-data
  node scripts/generate-mock-patients.mjs --check
  ```

---

## Backend API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, `model_source`, available X-ray/MRI models, FLOPs, RAG status |
| `GET` / `POST` | `/api/models/config` | Read or switch `model_source` (`huggingface` / `local` / `auto`) & trigger local downloads |
| `POST` / `GET` | `/api/models/download` · `/status` | Download checkpoints from Hugging Face to local `models/` & poll progress |
| `GET` / `POST` / `PUT` | `/api/patients` · `/sync` · `/{id}` | Local SQLite persistence for patient records & reports |
| `POST` | `/api/xray/predict` | Single X-ray image (`file`, optional `model_names`) |
| `POST` | `/api/mri/predict` | Single MRI volume (`file`, optional `threshold`) |
| `POST` | `/api/mri/predict/sample` | Dev sample MRI volume (`MRI_SAMPLE_FILENAME`) |
| `GET` | `/api/mri/categories` | MRI multi-label category list |
| `POST` | `/api/fusion` | Confidence-weighted X-ray + MRI grade fusion |
| `POST` | `/api/feedback/generate` | RAG-grounded clinical note generation |
| `POST` | `/predict` | Batch X-ray images (`files`, `model_names`) |
