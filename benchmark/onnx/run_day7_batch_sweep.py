import json
import sys
import hashlib
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

sys.path.insert(0, "research/benchmark/transitnexus-s1")
from bench_harness import run, save

CONFIG_PATH = Path("benchmark/config/day7_s1_sweep.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    config = json.loads(CONFIG_PATH.read_text())

    model_path = Path(config["runtime"]["model"])
    video_path = Path(config["input"]["video"])

    if not model_path.is_file() or not video_path.is_file():
        raise SystemExit("FAIL: Model or benchmark video missing")

    cap = cv2.VideoCapture(str(video_path))
    frames = []

    for _ in range(32):
        ok, frame = cap.read()
        if not ok:
            break

        frames.append(frame)

    cap.release()

    if len(frames) != 32:
        raise SystemExit(f"FAIL: Expected 32 frames, got {len(frames)}")

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )

    if session.get_providers()[0] != "CPUExecutionProvider":
        raise SystemExit("FAIL: CPUExecutionProvider is not active")

    input_name = session.get_inputs()[0].name

    predictor_model = YOLO("models/pothole/best.pt")
    predictor_model.predict(
        source=frames[0],
        imgsz=640,
        rect=False,
        device="cpu",
        verbose=False,
    )
    predictor = predictor_model.predictor
    predictor.imgsz = [640, 640]

    warmup = config["benchmark"]["warmup_iterations"]
    iterations = config["benchmark"]["timed_iterations"]
    batch_sizes = config["benchmark"]["batch_sweep"]["batch_sizes"]

    print("=== DAY 7 S1 BATCH SWEEP ===")
    print("Runtime:", ort.__version__)
    print("Provider:", session.get_providers())
    print("Precision: FP32")
    print("Resolution: 640x640")
    print("Warm-up:", warmup)
    print("Timed iterations:", iterations)
    print("Timing scope: preprocessed batch -> ONNX inference")

    for batch_size in batch_sizes:
        prepared_batches = []

        for index in range(4):
            start = index * batch_size
            batch_frames = frames[start:start + batch_size]

            if len(batch_frames) != batch_size:
                raise SystemExit(
                    f"FAIL: Incomplete input batch for batch size {batch_size}"
                )

            tensor = predictor.preprocess(batch_frames)
            array = tensor.cpu().numpy()

            expected = (batch_size, 3, 640, 640)

            if array.shape != expected:
                raise SystemExit(
                    f"FAIL: batch={batch_size}, "
                    f"expected={expected}, actual={array.shape}"
                )

            prepared_batches.append(array)

        # Verify a real inference before timing.
        test_output = session.run(
            None,
            {input_name: prepared_batches[0]},
        )[0]

        if not np.isfinite(test_output).all():
            raise SystemExit(
                f"FAIL: Non-finite output at batch size {batch_size}"
            )

        def infer(batch_input):
            output = session.run(None, {input_name: batch_input})
            if not np.isfinite(output[0]).all():
                raise RuntimeError("Non-finite ONNX output")

        latencies = run(
            infer,
            prepared_batches,
            warmup_iters=warmup,
            iters=iterations,
        )

        p50_batch_ms = float(np.percentile(latencies, 50))
        p95_batch_ms = float(np.percentile(latencies, 95))
        p99_batch_ms = float(np.percentile(latencies, 99))

        p50_per_frame_ms = p50_batch_ms / batch_size
        throughput_fps = batch_size * 1000.0 / p50_batch_ms

        output_dir = (
            Path("benchmark/results/day7_batch")
            / f"batch_{batch_size}"
        )

        metadata = {
            "experiment": "Day 7 S1 batch sweep",
            "imgsz": 640,
            "batch": batch_size,
            "warmup_iterations": warmup,
            "timed_iterations": iterations,
            "runtime": "ONNX Runtime",
            "runtime_version": ort.__version__,
            "provider": session.get_providers(),
            "precision": "FP32",
            "model": str(model_path),
            "model_sha256": sha256(model_path),
            "video": str(video_path),
            "timing_scope": "preprocessed batch to ONNX inference",
            "preprocessing": "Ultralytics DetectionPredictor, rect=False",
            "unique_preprocessed_batches": len(prepared_batches),
            "derived_metrics": {
                "p50_batch_latency_ms": p50_batch_ms,
                "p95_batch_latency_ms": p95_batch_ms,
                "p99_batch_latency_ms": p99_batch_ms,
                "p50_per_frame_latency_ms": p50_per_frame_ms,
                "throughput_frames_per_second": throughput_fps,
                "throughput_formula": "batch_size * 1000 / p50_batch_latency_ms"
            }
        }

        paths = save(latencies, output_dir, metadata=metadata)

        print(
            f"PASS batch={batch_size} "
            f"iterations={len(latencies)} "
            f"p50_batch={p50_batch_ms:.3f} ms "
            f"p50_per_frame={p50_per_frame_ms:.3f} ms "
            f"throughput={throughput_fps:.2f} frames/s"
        )
        print("Raw CSV:", paths["csv"])
        print("Metadata:", paths["json"])

    print("\nBATCH SWEEP: ALL CONFIGURATIONS COMPLETED")


if __name__ == "__main__":
    main()
