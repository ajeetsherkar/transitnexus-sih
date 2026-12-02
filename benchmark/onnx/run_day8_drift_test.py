import gc
import hashlib
import json
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

import sys
sys.path.insert(0, "research/benchmark/transitnexus-s1")
from bench_harness import run, save


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    model_path = Path("models/pothole/day7_dynamic_export/best.onnx")
    video_path = Path("data/benchmark/bench_clip_fixed.mp4")

    if not model_path.is_file() or not video_path.is_file():
        raise SystemExit("FAIL: Model or video missing")

    if ort.__version__ != "1.30.0":
        raise SystemExit(f"FAIL: Unexpected ONNX Runtime version {ort.__version__}")

    capture = cv2.VideoCapture(str(video_path))
    frames = []

    for _ in range(8):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)

    capture.release()

    if len(frames) != 8:
        raise RuntimeError(f"Expected 8 frames, received {len(frames)}")

    preprocessing_model = YOLO("models/pothole/best.pt")
    preprocessing_model.predict(
        source=frames[0],
        imgsz=640,
        rect=False,
        device="cpu",
        verbose=False,
    )

    predictor = preprocessing_model.predictor
    if predictor is None:
        raise RuntimeError("Ultralytics predictor initialization failed")

    prepared_inputs = []

    for frame in frames:
        tensor = predictor.preprocess([frame])
        array = tensor.cpu().numpy()

        if array.shape != (1, 3, 640, 640):
            raise RuntimeError(f"Unexpected input shape: {array.shape}")

        prepared_inputs.append(array)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected providers: {providers}")

    input_name = session.get_inputs()[0].name

    def infer(iteration):
        batch_input = prepared_inputs[iteration % len(prepared_inputs)]
        output = session.run(None, {input_name: batch_input})

        if not np.isfinite(output[0]).all():
            raise RuntimeError("Non-finite ONNX output")

    infer(0)
    gc.collect()

    print("=== DAY 8 S1 1000-ITERATION DRIFT TEST ===")
    print("ONNX Runtime:", ort.__version__)
    print("Provider:", providers)
    print("Precision: FP32")
    print("Intra-op threads: 4")
    print("Inter-op threads: 1")
    print("Input shape:", prepared_inputs[0].shape)
    print("Warm-up iterations: 20")
    print("Timed iterations: 1000")
    print("Block size: 100 iterations")

    latencies = run(
        infer,
        list(range(1000)),
        warmup_iters=20,
        iters=1000,
    )

    if len(latencies) != 1000:
        raise RuntimeError(f"Expected 1000 measurements, got {len(latencies)}")

    latencies = np.asarray(latencies, dtype=float)

    print("\nLATENCY BY CONSECUTIVE BLOCK")
    for start in range(0, 1000, 100):
        block = latencies[start:start + 100]
        print(
            f"Iterations {start + 1:04d}-{start + 100:04d}: "
            f"p50={np.percentile(block, 50):.3f} ms, "
            f"mean={np.mean(block):.3f} ms, "
            f"p95={np.percentile(block, 95):.3f} ms"
        )

    metadata = {
        "experiment": "Day 8 S1 1000-iteration latency drift test",
        "intra_op_num_threads": 4,
        "inter_op_num_threads": 1,
        "imgsz": 640,
        "batch": 1,
        "warmup_iterations": 20,
        "timed_iterations": 1000,
        "block_size": 100,
        "runtime": "ONNX Runtime",
        "runtime_version": ort.__version__,
        "provider": providers,
        "precision": "FP32",
        "model": str(model_path),
        "model_sha256": sha256(model_path),
        "video": str(video_path),
        "preprocessing": "Ultralytics DetectionPredictor, rect=False",
        "timing_scope": "preprocessed input to ONNX inference",
        "note": "Eight preprocessed frames are cycled through during timing",
    }

    output_dir = Path("benchmark/results/day8_s1/thermal_drift")
    paths = save(latencies.tolist(), output_dir, metadata=metadata)

    print("\nOVERALL")
    print(f"p50: {np.percentile(latencies, 50):.3f} ms")
    print(f"p95: {np.percentile(latencies, 95):.3f} ms")
    print(f"p99: {np.percentile(latencies, 99):.3f} ms")
    print(f"Mean: {np.mean(latencies):.3f} ms")
    print(f"Std: {np.std(latencies):.3f} ms")
    print("Latency CSV:", paths["csv"])
    print("Metadata JSON:", paths["json"])
    print("DAY 8 DRIFT TEST: PASS")


if __name__ == "__main__":
    main()
