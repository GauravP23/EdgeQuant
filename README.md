# EdgeQuant — Low-Latency AI Inference Engine

An event-driven market-data pipeline that extracts microstructure features in
C++, runs a Python-trained ONNX model with ONNX Runtime, applies a risk-aware
signal, and benchmarks every stage end-to-end.

**C++20 · Python · ONNX Runtime · scikit-learn · CMake · GoogleTest**

---

## What it demonstrates

- **Real-time pipeline:** market event → features → inference → signal → P&L.
- **C++ feature extraction** with incremental, allocation-free state.
- **ONNX model deployment** trained in Python, exported and quantized.
- **Low-latency engineering:** reusable buffers, single-threaded sessions, no
  copies in the hot path, per-stage timing.
- **Measured results:** p50/p95/p99 latency, throughput, CPU and RSS.
- **Python vs C++** inference comparison and **FP32 vs INT8** quantization.
- **Simulated trading:** risk filters, transaction costs, drawdown and win rate.
- **Performance dashboard** generated from raw benchmark JSON.

---

## Quick start

```bash
# 1. Python dependencies
python3 -m pip install --user -r requirements.txt

# 2. ONNX Runtime C++ package (NuGet → third_party/)
bash scripts/setup_onnxruntime.sh

# 3. One-command pipeline:
#    data → train/export → build/tests → C++/Python benchmarks → report
bash scripts/run_all.sh

# Open the dashboard
xdg-open reports/edgequant_report.html
```

Useful knobs:

```bash
ROWS=200000 RUNS=10 ITERATIONS=10000 bash scripts/run_all.sh
```

Manual commands:

```bash
python3 -m edgequant generate --rows 100000 --seed 42
python3 -m edgequant train
bash scripts/build.sh
ctest --test-dir build --output-on-failure
python3 -m pytest

./build/edgequant_replay --data data/test.csv \
  --model models/edgequant_fp32.onnx \
  --eval-start 20 --runs 5 --warmup-runs 2 --min-hold 20 \
  --out results/cpp_fp32.json --predictions-out results/predictions_fp32.csv

python3 -m edgequant benchmark-python \
  --model models/edgequant_fp32.onnx --iterations 5000 \
  --out results/python_fp32.json

python3 -m edgequant report
```

Optional Streamlit dashboard:

```bash
pip install streamlit
streamlit run dashboard/streamlit_app.py
```

---

## Measured results

100,000 synthetic events; 30,000 out-of-sample events; single-threaded ONNX
Runtime; Linux x86-64; latency includes feature extraction, inference and signal
logic for C++, and the ONNX `run()` call for Python.

| Pipeline | p50 | p95 | p99 | Events/s | Accuracy |
|---|---:|---:|---:|---:|---:|
| Python ONNX FP32 | 7.16 µs | 8.17 µs | 13.57 µs | 132,739 | 67.33% |
| Python ONNX INT8 | 7.41 µs | 7.83 µs | 13.61 µs | 129,252 | 67.33% |
| **C++ ONNX FP32** | **2.96 µs** | **3.09 µs** | **4.49 µs** | **327,384** | **67.33%** |
| **C++ ONNX INT8** | **2.97 µs** | **3.11 µs** | **3.72 µs** | **327,032** | **67.33%** |

**Pipeline speedup (FP32):** 2.42× at p50, 3.02× at p99, 2.47× throughput.

**Model quality:** 67.33% accuracy vs 51.72% majority baseline, F1 0.658, AUC 0.726.
FP32 and INT8 predictions agree on 100% of test events.

**INT8 finding:** median latency is unchanged because ONNX Runtime call overhead
dominates for this tiny model. The p99 result varies between runs in both
directions; in this run INT8 was lower (3.72 vs 4.49 µs), but it is not a
consistent win. Accuracy is identical. Model size grows slightly (618 → 670 B)
because quantization adds graph nodes. This is a measured result, not an
assumption that quantization always helps.

**Simulated trading:** +5.69% vs buy-and-hold −3.50%, max drawdown −1.19%, 50%
win rate, 1,840 position changes after costs and a 20-event minimum hold.
The trading result is illustrative, not investment advice.

> Numbers vary by machine. Run `bash scripts/run_all.sh` to reproduce your own.

---

## Architecture

```
 data/market.csv (synthetic LOB events or recorded ticks)
        │
        ▼
 ┌─────────────────────────────┐
 │ C++ FeatureExtractor        │  spread, imbalance, 1/5/20 returns,
 │ incremental ring buffers    │  20-event volatility, volume ratio, depth
 └──────────────┬──────────────┘
                ▼
 ┌─────────────────────────────┐
 │ ONNX Runtime (C++)          │  logistic model, FP32 or INT8,
 │ preallocated input buffer   │  single thread, probability output only
 └──────────────┬──────────────┘
                ▼
 ┌─────────────────────────────┐
 │ Signal & risk engine        │  thresholds, spread filter, min holding,
 │ P&L, drawdown, trades       │  commission + half-spread costs
 └──────────────┬──────────────┘
                ▼
 JSON benchmark + latency percentiles + HTML dashboard
```

### Data
`edgequant/data.py` generates a reproducible synthetic limit-order-book stream.
A persistent latent order flow drives future mid-price moves, so the model has a
real but noisy edge. Labels are the sign of the mid move over the next 10 events.
The test CSV includes 20 warm-up rows so C++ and Python evaluate exactly the same
out-of-sample events.

### Features
`spread_bps`, `imbalance`, `ret_1_bps`, `ret_5_bps`, `ret_20_bps`,
`vol_20_bps`, `volume_ratio`, `depth_log`.

The C++ implementation uses fixed-size ring buffers and running sums. Its output
is tested against the Python reference to `2e-4` tolerance.

### Model
StandardScaler + logistic regression trained chronologically (70/30 split), then
exported with `skl2onnx`. INT8 uses ONNX Runtime dynamic quantization.
Logistic regression is deliberate: small, fast, interpretable, and strong enough
to demonstrate the pipeline. An MLP option exists via `--model mlp`.

### Risk engine
- Long if `P(up) ≥ 0.60`, short if `P(up) ≤ 0.40`, otherwise flat.
- Reject entries when spread exceeds 6 bps.
- Minimum 20-event holding period to suppress churn.
- Costs: commission + half-spread on every position change.
- Simulated P&L is marked to mid; trades are also marked at entry/exit.

---

## Low-latency choices

- **C++ for the event loop.** Feature extraction and signal logic cost ~100 ns
  combined; Python integration overhead is removed.
- **Incremental features.** No per-event allocation; O(1) updates with ring
  buffers and running sums.
- **Preallocated ONNX input.** One buffer is reused; the tensor wraps it without
  copying data into a new allocation every event.
- **Only the probability output is requested**, avoiding the classifier's label
  output.
- **Single-threaded ORT sessions** avoid thread pool scheduling jitter.
- **Warm-up runs** exclude cold caches from measured percentiles.
- **Per-stage timing** separates feature, inference, signal and total latency.
- **CPU/RSS tracking** via `getrusage` and `/proc/self/status`.

The remaining bottleneck is ONNX Runtime call overhead (~2.8 µs of the ~2.9 µs
pipeline). A native logistic kernel would remove most of it, but the project
intentionally uses ONNX Runtime to demonstrate production model deployment.

---

## CLI

| Command | Purpose |
|---|---|
| `python3 -m edgequant generate` | Generate synthetic LOB CSV splits |
| `python3 -m edgequant train` | Train, export FP32/INT8 ONNX, evaluate |
| `python3 -m edgequant eval` | Evaluate an ONNX model on the test split |
| `python3 -m edgequant benchmark-python` | Measure Python ONNX latency |
| `python3 -m edgequant report` | Build HTML dashboard + markdown summary |
| `python3 -m edgequant pipeline` | End-to-end after the binary is built |

Native binaries:

- `build/edgequant_replay` — replay, latency, P&L, JSON/predictions
- `build/edgequant_features` — dump features for parity checks
- `build/edgequant_tests` — GoogleTest suite

---

## Project layout

```
edgequant/
├── edgequant/
│   ├── data.py            # synthetic LOB generation + splits
│   ├── features.py        # Python reference features
│   ├── model.py           # training, ONNX export, quantization
│   ├── benchmark.py       # Python ONNX latency/accuracy
│   ├── reporting.py       # HTML dashboard + markdown summary
│   └── cli.py             # python -m edgequant
├── cpp/
│   ├── include/edgequant/ # types, features, signal, metrics, ONNX wrapper
│   ├── src/               # implementation + replay/feature CLIs
│   └── tests/             # GoogleTest
├── dashboard/streamlit_app.py
├── scripts/
│   ├── setup_onnxruntime.sh
│   ├── build.sh
│   └── run_all.sh
├── tests/                 # 14 Python tests
├── CMakeLists.txt
└── requirements.txt
```

Generated `data/`, `models/`, `results/`, `reports/`, `build/` and
`third_party/` are gitignored and recreated by `run_all.sh`.

---

## Tests

```bash
ctest --test-dir build --output-on-failure   # 10 C++ tests
python3 -m pytest                            # 14 Python tests
```

Coverage includes:

- deterministic data and label correctness,
- warm-up and exact feature values,
- no-look-ahead feature construction,
- C++/Python feature parity,
- ONNX export/quantization accuracy and agreement,
- native replay accuracy matching Python,
- latency, P&L and prediction artifact structure,
- report generation.

---

## Limitations & next steps

- Data is synthetic; use real recorded LOB/tick CSV files for market conclusions.
- The simple open-event replay does not model queue position or partial fills.
- No live exchange connection (intentional, for reproducibility).
- The model is deliberately small; latency is dominated by runtime overhead.
- Next: native kernel benchmark vs ONNX Runtime, batched inference, limit-order
  fill simulation, and tick-level real data adapters.
