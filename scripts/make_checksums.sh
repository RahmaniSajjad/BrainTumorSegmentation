#!/usr/bin/env bash
# Refresh artifacts/CHECKSUMS.sha256 for the frozen evidence.
#
# Run only when you intentionally add or replace an artifact. The checksum file
# itself is excluded.
set -euo pipefail
ROOT="${BTS_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$ROOT"
find artifacts -type f ! -name CHECKSUMS.sha256 -print0 \
  | sort -z \
  | xargs -0 sha256sum > artifacts/CHECKSUMS.sha256
echo "wrote artifacts/CHECKSUMS.sha256 ($(wc -l < artifacts/CHECKSUMS.sha256) files)"
