# KneeXpert Desktop Applications (No Docker Required)

Ready-to-use multi-platform desktop apps running as a **single local Python process** serving both the prebuilt UI (`frontend/dist`) and FastAPI ML backend on `http://localhost:9000/?mode=desktop`.

- **No Docker required** and **no Node.js required at runtime**.
- **Works 100% offline (no Wi-Fi)** once first-time setup completes and you install your chosen models via **Settings → System → Model Storage → Local Models**.
- **Local SQLite database**: patient records, Grad-CAM heatmaps, and settings persist in `backend/data/kneexpert.db`.

## Prerequisite
- **Python 3.11+** (only used once on first launch to create `backend/.venv` and install packages; subsequent launches start offline in ~2 seconds).
- **Optional — Clinical Notes (Meditron3-8B)**: install [Ollama](https://ollama.com/download), pull [`hf.co/mradermacher/Meditron3-8B-GGUF:Q4_K_M`](https://huggingface.co/mradermacher/Meditron3-8B-GGUF), run `ollama create meditron3-8b -f backend/rag/Modelfile.meditron3`, and click **Verify Meditron** inside KneeXpert.

## Setup & Launch by OS
Run the interactive setup CLI first if you want to choose an installation folder and install an Applications/Desktop shortcut (`./scripts/setup.sh` on macOS/Linux, `scripts\setup.bat` on Windows). Or launch directly:
- **macOS**: Double-click `macos/KneeXpert.app` (stop with `macos/Stop-KneeXpert.command`).
  - If macOS Gatekeeper warns on first open from a zip file, right-click `KneeXpert.app` → **Open**, or run: `xattr -dr com.apple.quarantine application/macos/KneeXpert.app`
  - If you move `KneeXpert.app` outside the repo (e.g. into `/Applications`), it reads `~/.kneexpert/app_path` or prompts you once to select your `KneeXpert` folder.
- **Windows**: Double-click `windows\KneeXpert.bat` (stop with `windows\Stop-KneeXpert.bat`).
- **Linux**: Run `./application/linux/KneeXpert.sh` or double-click `application/linux/KneeXpert.desktop` (stop with `./application/linux/Stop-KneeXpert.sh`).
