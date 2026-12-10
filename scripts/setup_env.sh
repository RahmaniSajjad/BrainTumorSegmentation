#!/usr/bin/env bash
# Install the pinned SAM 2.1 source and wire it into the active environment.
#
#   bash scripts/setup_env.sh                  # clone + pip install -e
#   bash scripts/setup_env.sh --download-ckpt  # also fetch the base checkpoint
#   bash scripts/setup_env.sh --check          # only verify what is present
#
# Environment:
#   BTS_ROOT            repository root (default: parent of this script)
#   SAM2_COMMIT         pinned commit (default below)
#   SAM21_CKPT          checkpoint path (default: <root>/checkpoints/sam2.1_hiera_base_plus.pt)
#   SAM21_URL           checkpoint URL
#   PIP                 pip executable (default: python3 -m pip)
set -euo pipefail

ROOT="${BTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
SAM2_COMMIT="${SAM2_COMMIT:-2b90b9f5ceec907a1c18123530e92e794ad901a4}"
SAM2_REPO="${SAM2_REPO:-${ROOT}/env/sam2_repo}"
SAM21_CKPT="${SAM21_CKPT:-${ROOT}/checkpoints/sam2.1_hiera_base_plus.pt}"
SAM21_URL="${SAM21_URL:-https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt}"
SAM21_SHA256="a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5"
PIP="${PIP:-python3 -m pip}"
DOWNLOAD_CKPT=0
CHECK_ONLY=0

for arg in "$@"; do
  case "$arg" in
    --download-ckpt) DOWNLOAD_CKPT=1 ;;
    --check) CHECK_ONLY=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

sha256() { sha256sum "$1" | awk '{print $1}'; }

if [[ "$CHECK_ONLY" == 0 ]]; then
  if [[ ! -d "$SAM2_REPO/.git" ]]; then
    echo "== clone SAM 2 =="
    git clone https://github.com/facebookresearch/sam2.git "$SAM2_REPO"
  fi
  echo "== checkout pinned commit ${SAM2_COMMIT} =="
  git -C "$SAM2_REPO" fetch --all --tags
  git -C "$SAM2_REPO" checkout --detach "$SAM2_COMMIT"
  echo "== pip install -e =="
  $PIP install -e "$SAM2_REPO"
fi

if [[ "$DOWNLOAD_CKPT" == 1 && ! -f "$SAM21_CKPT" ]]; then
  echo "== download SAM 2.1 Hiera Base+ =="
  mkdir -p "$(dirname "$SAM21_CKPT")"
  curl -L --fail --retry 3 -o "$SAM21_CKPT.part" "$SAM21_URL"
  mv "$SAM21_CKPT.part" "$SAM21_CKPT"
fi

status=0
if [[ -f "$SAM21_CKPT" ]]; then
  got="$(sha256 "$SAM21_CKPT")"
  if [[ "$got" == "$SAM21_SHA256" ]]; then
    echo "checkpoint OK  $SAM21_CKPT"
  else
    echo "checkpoint MISMATCH  $SAM21_CKPT" >&2
    echo "  expected $SAM21_SHA256" >&2
    echo "  found    $got" >&2
    status=1
  fi
else
  echo "checkpoint missing: $SAM21_CKPT"
  echo "  run with --download-ckpt, or download it manually from"
  echo "  https://github.com/facebookresearch/sam2"
fi

if [[ -d "$SAM2_REPO" ]]; then
  echo "sam2 commit    $(git -C "$SAM2_REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "sam2 source    ${SAM2_REPO}"
fi
echo
echo "Activate the environment, then run:  make test"
exit "$status"
