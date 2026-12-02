# Day 9 S1 — Stage-wise Bottleneck Analysis

## Experimental setup

- Input: `data/raw/videos/mumbra_bhiwandi_01.mp4`
- Video: 1280x720, 30 FPS
- Detector image size: 480
- Warm-up: 20 frames
- Timed measurements: 200 frames
- Models: two YOLO models, with stage timings aggregated per video frame
- Measurement stages: decode, preprocessing, inference, NMS, ByteTrack, event creation

## Numerical bottleneck claim

Inference is the dominant measured stage in the TransitNexus pipeline.

It accounts for approximately 93.9% of the total measured stage time, with a mean latency of approximately 40.36 ms per frame. The total measured stage time is 42.9712 ms per frame.

The other stages contribute comparatively little:
- Decode: approximately 0.75 ms
- Preprocessing: approximately 1.10 ms
- NMS: approximately 0.36 ms
- ByteTrack: approximately 0.39 ms
- Event creation: negligible at the displayed precision

Therefore, inference is the primary performance bottleneck identified by this experiment.

## cProfile cross-check

The cProfile run recorded:
- 440 calls to the inference method
- 8.836 seconds cumulative inference time
- Approximately 20.08 ms per model call

The stage profiler measured approximately 39.91 ms of inference per frame during the cProfile run. This is consistent with two model calls per frame and supports the stage-level bottleneck finding.

cProfile adds instrumentation overhead, so its results are used as a function-level cross-check rather than as the baseline latency measurement.

## Comparison with Day 4

Day 4 PyTorch CPU FP32 end-to-end baseline:
- 640x640 input
- Batch size 1
- One pothole detection model
- 200 measurements
- Mean: 47.044 ms
- Median: 46.693 ms
- P95: 49.157 ms

Day 4 measured an already-decoded BGR frame through preprocessing, inference, and NMS. It excluded video decoding, model loading, and warm-up.

Day 9 uses two YOLO models at image size 480 and aggregates their stage timings per video frame. It also measures video decoding and event creation.

Because the model count, image size, and measurement scope differ, the Day 4 and Day 9 totals are not directly comparable. No speedup or regression claim is made from these totals.

## Conclusion

The Day 9 experiment identifies model inference as the dominant bottleneck, accounting for approximately 93.9% of measured stage time. Further optimization should prioritize inference while preserving detection quality and evaluating accuracy-latency trade-offs.
