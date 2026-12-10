#!/usr/bin/env bash
# Recreate the BTS python environment on a new machine.
#
#   bash scripts/setup_env.sh [/path/to/venv]
#
# Safe to re-run. Installs CPU torch explicitly: the default PyPI wheel pulls
# ~2.5 GB of CUDA libraries that are useless without a GPU.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "${ROOT}/.." && pwd)"
VENV="${1:-${REPO}/.venv-preproc}"

echo "== python =="
python3 --version

echo "== venv: ${VENV} =="
python3 -m venv "${VENV}" 2>/dev/null || true

# Some distro pythons ship venv without ensurepip; bootstrap pip if missing.
if ! "${VENV}/bin/python" -m pip --version >/dev/null 2>&1; then
  echo "   pip missing in venv - bootstrapping"
  curl -sSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
  "${VENV}/bin/python" /tmp/get-pip.py
fi
"${VENV}/bin/python" -m pip install -q --upgrade pip

echo "== torch (CPU build) =="
"${VENV}/bin/pip" install -q torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cpu

echo "== remaining requirements =="
"${VENV}/bin/pip" install -q -r "${ROOT}/requirements.txt"

echo
echo "== verify =="
"${VENV}/bin/python" - <<'EOF'
import importlib, sys
mods = ["pydicom","nibabel","SimpleITK","numpy","scipy","skimage","sklearn",
        "matplotlib","PIL","torch","torchvision","HD_BET","nnunetv2"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:14s} {getattr(mod,'__version__','ok')}")
    except Exception as e:
        bad.append((m, e)); print(f"  {m:14s} FAILED: {e}")
import torch
print(f"\n  torch threads: {torch.get_num_threads()}   CUDA: {torch.cuda.is_available()}")
sys.exit(1 if bad else 0)
EOF

echo
# dcm2niix -v exits non-zero even on success, so test for the binary itself
# rather than the exit status of a version probe.
if [ -x "${VENV}/bin/dcm2niix" ]; then
  echo "dcm2niix: $("${VENV}/bin/dcm2niix" -v 2>&1 | head -1)"
else
  echo "dcm2niix: MISSING"
fi
echo
echo "Done. Run pipeline commands with:  PYTHONPATH=${ROOT} ${VENV}/bin/python -m bts.<module>"
