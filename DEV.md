# KneeXpert Developer & Release Guide

Internal commands for testing, syncing model weights, and packaging a clean submission archive. (Keep this file out of the final submission zip if you only want user-facing docs in the archive.)

---

## 1. Pre-Submission Test Checklist

### Docker end-to-end test (recommended before zipping)
```bash
# Validate compose file
docker compose config -q

# Rebuild images from scratch and start desktop app
./scripts/start-desktop.sh --rebuild

# Verify backend health & model source
curl -s http://localhost:9000/health | python3 -m json.tool

# Test Hugging Face-only mode (simulates a fresh machine without local weights)
MODEL_SOURCE=huggingface docker compose up -d
curl -s http://localhost:9000/health | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['model_source'], len(d['xray_models_available']), d['mri_models_available'])"

# View logs if anything fails
docker compose logs -f

# Stop and clean up containers
./scripts/stop-desktop.sh
```

### Frontend checks
```bash
cd frontend
npm run seed:mock-data
node scripts/generate-mock-patients.mjs --check
npx tsc --noEmit -p tsconfig.app.json
npm run build
npm test
```

### Backend checks
```bash
# Syntax check core modules
python3 -m py_compile backend/shared/model_store.py backend/xray/loader.py backend/mri/macs_net.py backend/mri/deit_classifier.py backend/mri/pipeline.py backend/app.py

# Unit tests (model store + full pytest suite inside backend/.venv)
PYTHONPATH=backend backend/.venv/bin/python -m unittest -v backend/tests/test_model_store.py
cd backend && .venv/bin/pytest
```

### Launcher syntax check
```bash
bash -n scripts/start-desktop.sh scripts/stop-desktop.sh
```

---

## 2. Upload Model Weights to Hugging Face

Pushes all local `.pth` and `.safetensors` checkpoints from `backend/xray/models/` and `backend/mri/models/` to Hugging Face:

```bash
hf auth whoami
./scripts/upload_models_hf.sh qchau/kneexpert-models
```

Verify uploaded files via the HF API:

```bash
curl -s https://huggingface.co/api/models/qchau/kneexpert-models | python3 -c "import sys,json; d=json.load(sys.stdin); print('\n'.join(sorted(x['rfilename'] for x in d.get('siblings',[]))))"
```

---

## 3. Create a Clean Submission Zip

Build `frontend/dist` first (so recipients need zero Node.js to run the no-Docker Desktop App), then run from the parent directory of `KneeXpert/` to create `~/Downloads/KneeXpert.zip`:

```bash
cd frontend && npm run build && cd ../.. && rm -f ~/Downloads/KneeXpert.zip && zip -r ~/Downloads/KneeXpert.zip KneeXpert \
  -x "KneeXpert/.git/*" \
     "*/node_modules/*" \
     "*/.venv/*" \
     "*/venv/*" \
     "*/__pycache__/*" \
     "*.pyc" "*.pyo" \
     "*/.pytest_cache/*" \
     "*/.mypy_cache/*" \
     "*/.ruff_cache/*" \
     "*/.ipynb_checkpoints/*" \
     "KneeXpert/backend/rag/index/*" \
     "KneeXpert/backend/rag/trulens/*" \
     "KneeXpert/backend/rag/eval/results/*" \
     "KneeXpert/backend/.env" \
     "KneeXpert/frontend/.env" \
     "KneeXpert/.env" \
     "KneeXpert/DEV.md" \
     "KneeXpert/SECTION_4_3_KNEEXPERT_SYSTEM.md" \
     "*.pth" "*.pt" "*.safetensors" "*.ckpt" "*.h5" "*.keras" "*.onnx" "*.pb" "*.tflite" "*.mlmodel" \
     "*.db" "*.db-wal" "*.db-shm" "*.sqlite" "*.sqlite3" "*.pid" "*.log" \
     "KneeXpert/backend/data/samples/*/*.nii*" "*.dcm" "*.dicom" \
     "*.DS_Store" \
     "*/CLAUDE.md" "KneeXpert/CLAUDE.md" "KneeXpert/CLAUDE.local.md" "KneeXpert/.claude/*" "KneeXpert/.mcp.json"
```

Verify zip size and confirm `test-data/` is included while no secrets, caches, or heavy weights leaked:

```bash
ls -lh ~/Downloads/KneeXpert.zip
unzip -l ~/Downloads/KneeXpert.zip | grep "KneeXpert/test-data/"
unzip -l ~/Downloads/KneeXpert.zip | grep -E "\.env$|\.pth|\.safetensors|node_modules|\.venv|\.DS_Store|DEV\.md|kneexpert\.db|__pycache__" || echo "Clean!"
```
