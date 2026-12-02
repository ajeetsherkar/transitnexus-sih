# Day 8 Benchmark Reproduction Commands

## Environment setup
Run from the TransitNexus repository root.

```bash
source .venv/bin/activate
python --version
python -m pip install -r benchmark/requirements-day8.txt
python -m pip check
```

## Required inputs
- Model: `models/pothole/day7_dynamic_export/best.onnx`
- Video: `data/benchmark/bench_clip_fixed.mp4`
- Config: `benchmark/config/day8_s1_thread_sweep.json`

## 1. Thread-count sweep
```bash
python benchmark/onnx/run_day8_thread_sweep.py
```
Output: `benchmark/results/day8_s1/`
Summary: `benchmark/results/day8_s1/thread_sweep.csv`

## 2. Repeated process runs
```bash
python benchmark/onnx/run_day8_repeated_session.py launch_1
python benchmark/onnx/run_day8_repeated_session.py launch_2
python benchmark/onnx/run_day8_repeated_session.py launch_3
```
Output: `benchmark/results/day8_s1/repeated_runs/`

## 3. 1,000-iteration drift test
```bash
python benchmark/onnx/run_day8_drift_test.py
```
Output: `benchmark/results/day8_s1/thermal_drift/`

## Benchmark configuration
- Runtime: ONNX Runtime 1.30.0
- Execution provider: CPUExecutionProvider
- Precision: FP32
- Input resolution: 640 x 640
- Batch size: 1
- Inter-op threads: 1
- Warm-up iterations: 20
- Thread sweep: 200 timed iterations per configuration
- Repeated runs: 200 timed iterations per launch
- Drift test: 1,000 timed iterations

## Reproducibility note
These are reproducible commands derived from the scripts and configuration, not a recovered transcript of the original shell history.

Environment snapshot: `benchmark/results/env.json`
Raw results, metadata, terminal logs, and the S1 report are stored under `benchmark/results/day8_s1/`.
