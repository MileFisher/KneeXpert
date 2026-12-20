#!/usr/bin/env bash
set -euo pipefail

HF_REPO="${1:-qchau/kneexpert-models}"

hf upload "$HF_REPO" backend/xray/models xray \
  --repo-type model --no-private \
  --include "*.pth" --include "*.safetensors" \
  --commit-message "Upload X-ray checkpoints"

hf upload "$HF_REPO" backend/mri/models mri \
  --repo-type model --no-private \
  --include "*.pth" --include "*.safetensors" \
  --commit-message "Upload MRI checkpoints"

echo "Uploaded to https://huggingface.co/${HF_REPO}"
