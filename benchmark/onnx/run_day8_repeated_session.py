import gc
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

sys.path.insert(0, "research/benchmark/transitnexus-s1")
from bench_harness import run, save


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in {
        "launch_1", "launch_2", "launch_3"
    }:
        raise SystemExit(
            "Usage: python benchmark/onnx/run_day8_repeated_session.py "
            "launch_1|launch_2|launch_3"
        )

    run_id = sys.argv[1]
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

    def infer(batch_input):
        output = session.run(None, {input_name: batch_input})
        if not np.isfinite(output[0]).all():
            raise RuntimeError("Non-finite ONNX output")

    infer(prepared_inputs[0])
    gc.collect()

    print("=== DAY 8 S1 REPEATED PROCESS RUN ===")
    print("Run ID:", run_id)
    print("ONNX Runtime:", ort.__version__)
    print("Provider:", providers)
    print("Precision: FP32")
    print("Intra-op threads: 4")
    print("Inter-op threads: 1")
    print("Input shape:", prepared_inputs[0].shape)
    print("Warm-up iterations: 20")
    print("Timed iterations: 200")

    latencies = run(
        infer,
        prepared_inputs,
        warmup_iters=20,
        iters=200,
    )

    if len(latencies) != 200:
        raise RuntimeError(f"Expected 200 measurements, got {len(latencies)}")

    metadata = {
        "experiment": "Day 8 S1 repeated process noise test",
        "run_id": run_id,
        "intra_op_num_threads": 4,
        "inter_op_num_threads": 1,
        "imgsz": 640,
        "batch": 1,
        "warmup_iterations": 20,
        "timed_iterations": 200,
        "runtime": "ONNX Runtime",
        "runtime_version": ort.__version__,
        "provider": providers,
        "precision": "FP32",
        "model": str(model_path),
        "model_sha256": sha256(model_path),
        "video": str(video_path),
        "preprocessing": "Ultralytics DetectionPredictor, rect=False",
        "timing_scope": "preprocessed input to ONNX inference",
    }

    output_dir = Path("benchmark/results/day8_s1/repeated_runs") / run_id
    paths = save(latencies, output_dir, metadata=metadata)

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))

    print(f"p50: {p50:.3f} ms")
    print(f"p95: {p95:.3f} ms")
    print(f"p99: {p99:.3f} ms")
    print(f"FPS: {1000.0 / p50:.2f}")
    print("Latency CSV:", paths["csv"])
    print("Metadata JSON:", paths["json"])
    print(f"DAY 8 {run_id.upper()}: PASS")


if __name__ == "__main__":
    main()
