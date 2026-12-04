#!/usr/bin/env bash
# End-to-end: data → model → native build/tests → benchmarks → dashboard.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"
PYTHON="${PYTHON:-python3}"
ROWS="${ROWS:-100000}"
SEED="${SEED:-42}"
RUNS="${RUNS:-20}"
ITERATIONS="${ITERATIONS:-10000}"

echo "== 1/6 ONNX Runtime C++ =="
bash scripts/setup_onnxruntime.sh

echo "== 2/6 Synthetic LOB data =="
"$PYTHON" -m edgequant generate --rows "$ROWS" --seed "$SEED"

echo "== 3/6 Train + export ONNX (FP32/INT8) =="
"$PYTHON" -m edgequant train

echo "== 4/6 Build C++ engine + tests =="
bash scripts/build.sh
ctest --test-dir build --output-on-failure

echo "== 5/6 Benchmarks =="
mkdir -p results reports
./build/edgequant_replay \
  --data data/test.csv --model models/edgequant_fp32.onnx \
  --eval-start 20 --runs "$RUNS" --warmup-runs 2 --min-hold 20 \
  --out results/cpp_fp32.json --predictions-out results/predictions_fp32.csv
./build/edgequant_replay \
  --data data/test.csv --model models/edgequant_int8.onnx \
  --eval-start 20 --runs "$RUNS" --warmup-runs 2 --min-hold 20 \
  --out results/cpp_int8.json
"$PYTHON" -m edgequant benchmark-python \
  --model models/edgequant_fp32.onnx --iterations "$ITERATIONS" \
  --out results/python_fp32.json
"$PYTHON" -m edgequant benchmark-python \
  --model models/edgequant_int8.onnx --iterations "$ITERATIONS" \
  --out results/python_int8.json

echo "== 6/6 Dashboard =="
"$PYTHON" -m edgequant report

echo
echo "Done. Open reports/edgequant_report.html"
