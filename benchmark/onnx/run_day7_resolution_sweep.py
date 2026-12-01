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

    for _ in range(8):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()

    if len(frames) != 8:
        raise SystemExit(f"FAIL: Expected 8 video frames, got {len(frames)}")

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

    resolutions = config["benchmark"]["resolution_sweep"]["imgsz"]
    warmup = config["benchmark"]["warmup_iterations"]
    iterations = config["benchmark"]["timed_iterations"]

    print("=== DAY 7 S1 RESOLUTION SWEEP ===")
    print("Runtime:", ort.__version__)
    print("Provider:", session.get_providers())
    print("Precision:", config["runtime"]["precision"])
    print("Warm-up:", warmup)
    print("Timed iterations:", iterations)
    print("Timing scope: preprocessed input -> ONNX inference")

    for imgsz in resolutions:
        predictor.imgsz = [imgsz, imgsz]

        prepared = []
        for frame in frames:
            tensor = predictor.preprocess([frame])
            array = tensor.cpu().numpy()

            expected = (1, 3, imgsz, imgsz)
            if array.shape != expected:
                raise SystemExit(
                    f"FAIL: Resolution {imgsz}: "
                    f"expected {expected}, got {array.shape}"
                )
            prepared.append(array)

        # Validate one real inference before timing.
        test_output = session.run(None, {input_name: prepared[0]})[0]
        if not np.isfinite(test_output).all():
            raise SystemExit(f"FAIL: Non-finite output at {imgsz}")

        def infer(batch_input):
            output = session.run(None, {input_name: batch_input})
            if not np.isfinite(output[0]).all():
                raise RuntimeError("Non-finite ONNX output")

        latencies = run(
            infer,
            prepared,
            warmup_iters=warmup,
            iters=iterations,
        )

        output_dir = Path("benchmark/results/day7_resolution") / f"imgsz_{imgsz}"

        metadata = {
            "experiment": "Day 7 S1 resolution sweep",
            "imgsz": imgsz,
            "batch": 1,
            "warmup_iterations": warmup,
            "timed_iterations": iterations,
            "runtime": "ONNX Runtime",
            "runtime_version": ort.__version__,
            "provider": session.get_providers(),
            "precision": "FP32",
            "model": str(model_path),
            "model_sha256": sha256(model_path),
            "video": str(video_path),
            "timing_scope": "preprocessed input to ONNX inference",
            "preprocessing": "Ultralytics DetectionPredictor, rect=False",
        }

        paths = save(latencies, output_dir, metadata=metadata)

        print(
            f"PASS imgsz={imgsz} "
            f"iterations={len(latencies)} "
            f"p50={np.percentile(latencies, 50):.3f} ms "
            f"p95={np.percentile(latencies, 95):.3f} ms "
            f"p99={np.percentile(latencies, 99):.3f} ms"
        )
        print("Raw CSV:", paths["csv"])
        print("Metadata:", paths["json"])

    print("\nRESOLUTION SWEEP: ALL CONFIGURATIONS COMPLETED")


if __name__ == "__main__":
    main()
