#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")" && pwd)
mode=${1:-evaluate}
case "$mode" in sample|evaluate|train) ;; *) echo "Usage: bash reproduce.sh [sample|evaluate|train]" >&2; exit 2;; esac
py=$(command -v "${PYTHON:-python3}")
"$py" - <<'PY'
import numpy, torch
if numpy.__version__ != "2.3.5" or torch.__version__ != "2.5.1+cpu":
    raise SystemExit("Install the pinned NumPy and CPU PyTorch versions in README.md.")
PY
work=$(mktemp -d "${TMPDIR:-/tmp}/mindral-run-XXXXXXXX")
echo "Working directory: $work"
cd "$repo"
echo 'f5585ed6d1dd6d7ed40a781dbc3457ae577ae584d27afcb08c9c9a2c8e080d96  Mindral-Ternary-Stories.zip' | sha256sum -c -
"$py" -m zipfile -e Mindral-Ternary-Stories.zip "$work/reference"
(cd "$work/reference" && sha256sum --quiet -c SHA256SUMS)
export PYTHON="$py" BLACKFORGE="$repo" OMP_WAIT_POLICY=PASSIVE
src="$work/reference/src"
cd "$work"
bash "$src/run.sh" build
if [[ $mode != train ]]; then
    cp reference/runs/*.mts reference/runs/vocab.bft runs/
fi
if [[ $mode == sample ]]; then
    "$py" "$src/neural.py" sample --model runs/wide.mts --vocab runs/vocab.bft --cache 0.05 --seed 7 >sample.txt
    cmp reference/runs/cache-sample.txt sample.txt
    cat sample.txt
    echo "PASS fixed-seed sample matches byte for byte"
    exit
fi
bash "$src/run.sh" data
cmp data/splits.json reference/results/splits.json
cmp runs/vocab.bft reference/runs/vocab.bft
if [[ $mode == train ]]; then bash "$src/run.sh" train; fi
bash "$src/run.sh" evaluate
"$py" "$src/check.py"
"$py" - <<'PY'
import json, math
from pathlib import Path
def read(root, name):
    return json.loads((Path(root)/"runs"/name).read_text())
def close(actual, target):
    if not math.isclose(actual, target, rel_tol=0, abs_tol=1e-5):
        raise SystemExit(f"Score mismatch: {actual} vs {target}")
actual, target = (read(r, "summary.json") for r in (".", "reference"))
for name, ref in target["models"].items():
    got = actual["models"][name]
    if got["parameters"] != ref["parameters"]:
        raise SystemExit(f"{name}: parameter count mismatch")
    close(got["test_bpb"], ref["test_bpb"])
    print(f"{name}: {got['test_bpb']:.6f} bits/byte")
actual, target = (read(r, "cache-confirm.json") for r in (".", "reference"))
for key in ("stories", "bytes", "selected"):
    assert actual[key] == target[key], key
for key in ("base_bpb", "cache_bpb"):
    close(actual[key], target[key])
print(f"Cache: {actual['cache_bpb']:.6f} bits/byte on {actual['stories']} stories")
print("PASS reference scores matched")
PY
