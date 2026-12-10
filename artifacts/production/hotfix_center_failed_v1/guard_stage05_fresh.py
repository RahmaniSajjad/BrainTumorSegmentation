#!/usr/bin/env python3
"""Fail closed if canonical Stage-05 outputs already exist.

Stage 05 is not resumable across a change of stability root: the source
validator keys stale records only by schema/checkpoint. This external guard
therefore refuses every canonical validation or frozen-validation output rather
than deleting it automatically.
"""
from __future__ import annotations
import argparse
from pathlib import Path


def existing_canonical_outputs(metrics: Path) -> list[Path]:
    paths = list(metrics.glob("prod_val*"))
    paths += list(metrics.glob("prod_frozen_val_part*_val.json"))
    return sorted(set(paths), key=lambda p: p.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, default=Path("runs/metrics"))
    a = ap.parse_args()
    found = existing_canonical_outputs(a.metrics)
    if found:
        print("STAGE 05 FRESHNESS: REFUSE")
        for path in found:
            print(path)
        raise SystemExit(
            "canonical Stage-05 artifacts exist; inspect/archive them manually "
            "and use a new documented production run")
    print("STAGE 05 FRESHNESS: PASS")

if __name__ == "__main__":
    main()
