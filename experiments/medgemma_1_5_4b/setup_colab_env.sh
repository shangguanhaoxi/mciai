#!/usr/bin/env bash
# Create an isolated MedGemma Python environment while reusing Colab's CUDA PyTorch.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_DIR="${MEDGEMMA_ENV_DIR:-/content/venvs/medgemma_15_4b}"
BASE_PYTHON="${BASE_PYTHON:-python}"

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

# Python 3.13 builds in some Colab images fail while bootstrapping ensurepip.
# Create the venv without pip, then use the base interpreter's pip --python
# option to bootstrap pip into the target environment.
if [[ -x "$ENV_DIR/bin/python" ]] && "$ENV_DIR/bin/python" -c "import pip" >/dev/null 2>&1; then
  echo "A working venv already exists; reusing it."
else
  if [[ -e "$ENV_DIR" ]]; then
    echo "Removing incomplete venv from the previous failed setup."
    rm -rf "$ENV_DIR"
  fi
  "$BASE_PYTHON" -m venv --system-site-packages --without-pip "$ENV_DIR"
fi

echo "[3/4] Bootstrapping pip and installing MedGemma dependencies..."
"$BASE_PYTHON" -m pip --python "$ENV_DIR" install --upgrade pip
# Install the experiment's direct dependencies into the venv itself.
# --no-deps is intentional: the venv inherits the already-tested CUDA torch
# and common runtime libraries from Colab, avoiding a second torch/CUDA install.
# --ignore-installed ensures packages visible in system-site-packages are still
# installed locally in this venv instead of silently reused from Qwen's base env.
"$BASE_PYTHON" -m pip --python "$ENV_DIR" install \
  --ignore-installed --no-deps \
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
from pathlib import Path

env_dir = Path(sys.prefix).resolve()
for package in (transformers, peft, accelerate, huggingface_hub):
    package_path = Path(package.__file__).resolve()
    print(package.__name__, "loaded from:", package_path)
    assert env_dir in package_path.parents, (
        f"{package.__name__} was not installed inside the MedGemma venv: {package_path}"
    )
print("torch loaded from:", Path(torch.__file__).resolve())
assert env_dir not in Path(torch.__file__).resolve().parents, (
    "Expected to reuse Colab's base CUDA PyTorch rather than install a second torch."
)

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
assert tuple(int(x) for x in huggingface_hub.__version__.split(".")[:2]) >= (2, 4)
print("MEDGEMMA_VENV_SETUP_OK")
PY

echo "MedGemma environment is ready: $ENV_DIR"
echo "Use: $ENV_DIR/bin/python for ALL MedGemma scripts."
