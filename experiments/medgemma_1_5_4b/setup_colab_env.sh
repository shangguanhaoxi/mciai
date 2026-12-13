#!/usr/bin/env bash
# Create an isolated MedGemma Python environment while reusing Colab's CUDA PyTorch.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "\${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_DIR="\${MEDGEMMA_ENV_DIR:-/content/venvs/medgemma_15_4b}"
BASE_PYTHON="\${BASE_PYTHON:-python}"

echo "[1/4] Checking the Colab base Python and CUDA PyTorch..."
"$BASE_PYTHON" - <<'PY'
import sys
print("Base Python:", sys.version)
try:
    import torch
except Exception as exc:
    raise SystemExit(f"Cannot import Colab PyTorch: {exc}")
print("Base torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Select a GPU runtime before continuing.")
print("GPU:", torch.cuda.get_device_name(0))
print("BF16 supported:", torch.cuda.is_bf16_supported())
if not torch.cuda.is_bf16_supported():
    raise SystemExit("This experiment requires a BF16-capable GPU (e.g. L4/A100).")
PY

echo "[2/4] Creating isolated venv at $ENV_DIR ..."
mkdir -p "$(dirname "$ENV_DIR")"
"$BASE_PYTHON" -m venv --system-site-packages "$ENV_DIR"

echo "[3/4] Installing MedGemma dependencies inside the venv..."
"$ENV_DIR/bin/python" -m pip install --upgrade pip
"$ENV_DIR/bin/python" -m pip install \
  -r "$REPO_ROOT/experiments/medgemma_1_5_4b/requirements-colab.txt"

echo "[4/4] Verifying isolated packages and inherited CUDA PyTorch..."
"$ENV_DIR/bin/python" - <<'PY'
import sys
import torch
import transformers
import peft
import accelerate
import huggingface_hub
import numpy
import pandas
import nrrd
from PIL import Image

print("Python:", sys.executable)
print("Python version:", sys.version.split()[0])
print("torch:", torch.__version__, "(inherited from Colab)")
print("transformers:", transformers.__version__)
print("peft:", peft.__version__)
print("accelerate:", accelerate.__version__)
print("huggingface_hub:", huggingface_hub.__version__)
print("numpy:", numpy.__version__)
print("pandas:", pandas.__version__)
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("BF16:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
assert torch.cuda.is_available(), "CUDA is not available."
assert torch.cuda.is_bf16_supported(), "BF16 is not supported by this GPU."
assert transformers.__version__ == "5.27.0", transformers.__version__
assert peft.__version__ == "0.22.0", peft.__version__
print("MEDGEMMA_VENV_SETUP_OK")
PY

echo "MedGemma environment is ready: $ENV_DIR"
echo "Use: $ENV_DIR/bin/python for ALL MedGemma scripts."
