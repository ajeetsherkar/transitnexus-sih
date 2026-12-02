# Day 10 — Accuracy vs Latency Conclusion

## Best Measured Accuracy–Latency Trade-off

Configuration: ONNX Runtime FP32, 320x320

Validation metrics:
- Precision: 0.772917
- Recall: 0.696335
- mAP@50: 0.759396
- mAP@50-95: 0.374180
- Validation images: 260
- Ground-truth instances: 573

Controlled model-only latency:
- p50: 9.717 ms
- p95: 9.796 ms
- FPS-equivalent from p50: 102.91

The ORT FP32 320x320 configuration matches the PyTorch FP32 320x320 validation accuracy metrics to the reported precision. Its controlled median latency is 9.717 ms, compared with 15.604 ms for PyTorch FP32 at the same resolution, giving approximately 1.61x lower median latency.

Among the seven tested configurations, ORT FP32 320x320 provides the strongest measured accuracy–latency trade-off.

## Configuration to Avoid

Configuration: ONNX Runtime INT8, 640x640

Validation metrics:
- Precision: 0.000000
- Recall: 0.000000
- mAP@50: 0.000000
- mAP@50-95: 0.000000

Controlled model-only latency:
- p50: 14.014 ms
- p95: 21.590 ms
- FPS-equivalent from p50: 71.36

Although INT8 has lower latency than ORT FP32 at 640x640, it produces zero validation accuracy in this experiment. It must not be considered a usable optimization in its current state.

## Interpretation

- ORT FP32 at 320x320 is the best measured trade-off among the tested configurations.
- PyTorch FP32 and ORT FP32 produce matching validation accuracy metrics to the reported precision at all three tested resolutions.
- Increasing resolution from 320x320 to 480x480 and 640x640 did not improve validation accuracy in these experiments.
- ORT FP32 has lower controlled model-only p50 latency than PyTorch FP32 at each tested resolution.
- INT8 requires investigation before it can be considered for deployment.

## Measurement Scope and Limitations

Validation accuracy:
- Measured using 260 validation images containing 573 ground-truth instances.
- One validation run was performed per configuration.
- The reported precision, recall, mAP@50, and mAP@50-95 are validation metrics.

Controlled latency:
- 20 warm-up iterations followed by 200 timed iterations per configuration.
- Batch size: 1.
- CPU execution.
- Timing scope: preprocessed input to raw predictions.
- Preprocessing is outside the timed region.
- p50 and p95 are controlled model-only latency measurements, not end-to-end application latency.

FPS-equivalent:
- Calculated as 1000 / p50_ms.
- This is a median-latency equivalent, not measured stream throughput.

The Ultralytics validation-reported inference_ms_per_image values in the CSV are separate measurements from the controlled p50 and p95 latency values. They must not be treated as interchangeable.

These results describe the tested hardware, software, models, dataset, and configurations. They do not establish end-to-end application performance or deployment performance on other hardware.
