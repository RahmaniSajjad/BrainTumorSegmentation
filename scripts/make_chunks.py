#!/usr/bin/env python3
"""Create deterministic, disjoint, nonempty chunks from a locked case list."""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from paths import MANIFEST_DIR


def make_chunks(cases, n):
    cases = list(cases)
    if n < 1:
        raise ValueError("number of chunks must be positive")
    if not cases:
        raise ValueError("source case list is empty")
    if len(cases) != len(set(cases)):
        raise ValueError("source case list contains duplicates")
    if n > len(cases):
        raise ValueError("number of chunks exceeds number of cases")
    chunks = [cases[index::n] for index in range(n)]
    flattened = [case for chunk in chunks for case in chunk]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(cases):
        raise AssertionError("chunk coverage/disjointness failure")
    if any(not chunk for chunk in chunks):
        raise AssertionError("empty chunk")
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        choices=["train", "val", "test", "earlystop_val", "multiprompt_test"],
        required=True)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()

    with open(os.path.join(MANIFEST_DIR, "manifest_v1.json"),
              encoding="utf-8") as handle:
        manifest = json.load(handle)
    cases = (manifest[args.source]
             if args.source in ("earlystop_val", "multiprompt_test")
             else manifest["split"][args.source])
    try:
        chunks = make_chunks(cases, args.n)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    os.makedirs(os.path.dirname(args.prefix) or ".", exist_ok=True)
    paths = []
    for index, chunk in enumerate(chunks):
        path = f"{args.prefix}_{index}.json"
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(chunk, handle, indent=1)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        paths.append(path)
    print(json.dumps({"source": args.source, "n_total": len(cases),
                      "sizes": [len(chunk) for chunk in chunks],
                      "paths": paths}, indent=1))


if __name__ == "__main__":
    main()
