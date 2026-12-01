# Day 6 — S1: Precision Experiment Plan

## Hardware and environment

- Device: Apple MacBook Air, Apple M2
- CPU: 8 cores (4 performance, 4 efficiency)
- Memory: 8 GB
- Architecture: arm64
- OS: macOS 26.5.2
- Python: 3.11.13
- PyTorch: 2.14.0
- ONNX Runtime: 1.30.0

## Available execution capabilities

- PyTorch MPS: available
- CUDA: unavailable
- ONNX Runtime CoreMLExecutionProvider: available
- ONNX Runtime CPUExecutionProvider: available
- ONNX Runtime static quantization imports: available

## Precision variants to attempt

| Variant | Planned execution path | Decision |
|---|---|---|
| FP32 | Existing ONNX Runtime baseline | Reference |
| FP16 | Half-precision export; test ONNX Runtime CoreML provider | Attempt |
| INT8 static | ONNX Runtime static quantization, CPU, QDQ format | Attempt |

## Constraints and failure handling

- CUDA-specific FP16 execution is unavailable.
- PyTorch MPS availability does not guarantee ONNX CoreML compatibility.
- Verify actual execution-provider assignment and successful inference.
- Use 100 representative TRAINING frames for INT8 calibration only.
- Never use validation frames for calibration.
- If a variant fails, preserve its error message and document the likely cause.
- Do not report an export as a successful inference benchmark.

## Benchmark plan

- 20 warm-up iterations.
- 200 timed iterations.
- Same input frames and thread settings across variants.
- Record model file size, latency, throughput, and failures.
- Compare against FP32 on 50 frames and record maximum score difference.

## Status

Task 1 — hardware inspection and precision plan: documented.
Task 2 onward: pending.
