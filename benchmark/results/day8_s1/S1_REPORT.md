# Day 8 — S1: Thread Sweep and Repeated Sessions

**Date:** 2 December 2026  
**Platform:** Apple M2, 8 logical cores, 8 GB RAM, macOS 26.5.2  
**Runtime:** ONNX Runtime 1.30.0, CPUExecutionProvider, FP32

## 1. Objective and fixed configuration

Measure inference latency across intra-op thread counts, quantify repeated-process variability, and inspect latency over a 1,000-iteration run.

- Model: `models/pothole/day7_dynamic_export/best.onnx`
- Model SHA-256: `da91105f75e3f99d0c59f68cf7c8c0495630c125fa9b63e9a54d014deb725113`
- Input: 640 × 640, batch size 1
- Inter-op threads: 1
- Intra-op thread sweep: 1, 2, 4, 8
- Warm-up: 20 iterations
- Timed iterations: 200 per thread setting and repeated launch
- Input preparation: Ultralytics DetectionPredictor, `rect=False`
- Timing scope: preprocessed input to ONNX inference; video decoding and preprocessing are excluded.

## 2. Thread sweep

| Intra-op threads | p50 (ms) | p95 (ms) | p99 (ms) | FPS |
|---:|---:|---:|---:|---:|
| 1 | 110.357 | 124.883 | 142.844 | 9.06 |
| 2 | 59.561 | 66.101 | 77.105 | 16.79 |
| 4 | 33.244 | 39.640 | 48.129 | 30.08 |
| 8 | 34.253 | 39.116 | 44.841 | 29.19 |

**Finding:** Four intra-op threads produced the lowest p50 latency (33.244 ms) and highest measured FPS (30.08). Eight threads did not improve on four threads.

## 3. Repeated process launches

| Launch | Timestamp | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Std (ms) |
|---|---|---:|---:|---:|---:|---:|
| Launch 1 | 20261202_010441 | 33.331 | 51.326 | 60.806 | 37.783 | 7.663 |
| Launch 2 | 20261202_015017 | 33.496 | 38.422 | 42.149 | 34.310 | 1.867 |
| Launch 3 | 20261202_113149 | 74.679 | 105.921 | 151.201 | 78.950 | 13.993 |

Launch 1 and Launch 2 were close in p50 latency. Launch 3 was performed after an approximately 10-hour gap and was substantially slower.

### Run-to-run variability

- Median of the three run medians: **33.496 ms**
- Range of run medians: **41.348 ms**
- Mean of run medians: **47.168 ms**
- Sample standard deviation of run medians: **23.825 ms**
- Between-run CV of run medians: **50.51%**
- Within-run CVs: Launch 1 = 20.28%; Launch 2 = 5.44%; Launch 3 = 17.72%.

**Finding:** Between-run variability is substantial and larger than the within-run variability of the individual launches when comparing the CVs. The third launch must not be discarded simply because it is slower.

## 4. 1,000-iteration latency drift test

- Configuration: 4 intra-op threads, 1 inter-op thread, 640 × 640, batch 1, FP32.
- Warm-up: 20 iterations; timed: 1,000 iterations.
- Eight preprocessed frames were cycled through during the timed run.

| Iterations | p50 (ms) | Mean (ms) | p95 (ms) |
|---|---:|---:|---:|
| 0001–0100 | 39.059 | 42.177 | 53.436 |
| 0101–0200 | 37.909 | 40.696 | 49.686 |
| 0201–0300 | 33.792 | 36.180 | 49.003 |
| 0301–0400 | 33.971 | 33.968 | 34.117 |
| 0401–0500 | 34.211 | 36.043 | 48.519 |
| 0501–0600 | 34.649 | 34.859 | 36.152 |
| 0601–0700 | 37.300 | 39.503 | 55.829 |
| 0701–0800 | 39.389 | 45.457 | 64.987 |
| 0801–0900 | 35.996 | 37.657 | 45.322 |
| 0901–1000 | 35.967 | 37.110 | 41.760 |

![Latency drift plot](latency_drift_1000_iterations.png)

- Overall p50: **35.755 ms**
- Overall p95: **51.210 ms**
- Overall p99: **63.945 ms**
- Overall mean: **38.365 ms**
- Overall standard deviation: **7.622 ms**

**Finding:** The block measurements fluctuate. They do not show a clear, sustained upward trend from the beginning to the end of the run. This run does not establish thermal throttling. Direct temperature measurements were not collected, so thermal behavior cannot be confirmed or ruled out.

## 5. Conclusions

1. Four intra-op threads were the best setting among the tested thread counts for p50 latency and FPS.
2. Eight threads did not improve performance over four threads.
3. The median of the three repeated-run medians was 33.496 ms, with a 41.348 ms range.
4. Launch 3 was a substantial outlier after a long gap; environmental causes have not been established.
5. The 1,000-iteration run showed latency fluctuations, not a clear continuous upward drift.

## 6. Limitations and reproducibility notes

- Only ONNX inference was timed; preprocessing and video decoding were outside the timed region.
- Three process launches are a small sample and do not establish a stable long-term performance distribution.
- The 10-hour gap before Launch 3 is recorded as an experimental condition.
- No direct CPU temperature or thermal-state telemetry was captured.
- The repeated-run Launch 2 folder contains an additional earlier output pair; the analysis uses the explicitly identified `20261202_015017` run only.

## 7. Output artifacts

- `thread_sweep.csv` and the per-thread raw CSV/metadata files
- `repeated_runs/launch_1/`, `repeated_runs/launch_2/`, `repeated_runs/launch_3/`
- `thermal_drift/20261202_113632_latency.csv`
- `thermal_drift/20261202_113632_meta.json`
- `latency_drift_1000_iterations.png`
