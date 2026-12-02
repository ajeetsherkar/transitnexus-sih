import csv
import gc
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

sys.path.insert(0, "research/benchmark/transitnexus-s1")
from bench_harness import run, save


CONFIG_PATH = Path("benchmark/config/day8_s1_thread_sweep.json")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frames(video_path, count=8):
    capture = cv2.VideoCapture(str(video_path))
    frames = []

    for _ in range(count):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)

    capture.release()

    if len(frames) != count:
        raise RuntimeError(
            f"Expected {count} frames, received {len(frames)}"
        )

    return frames


def main():
    config = json.loads(CONFIG_PATH.read_text())

    model_path = Path(config["runtime"]["model"])
    video_path = Path(config["input"]["video"])

    if not model_path.is_file() or not video_path.is_file():
        raise SystemExit("FAIL: Model or benchmark video missing")

    if ort.__version__ != config["runtime"]["version"]:
        raise SystemExit(
            f"FAIL: Expected ONNX Runtime "
            f"{config['runtime']['version']}, found {ort.__version__}"
        )

    frames = load_frames(video_path)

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
            raise RuntimeError(
                f"Unexpected input shape: {array.shape}"
            )

        prepared_inputs.append(array)

    thread_counts = config["thread_sweep"]["intra_op_num_threads"]
    inter_op_threads = config["thread_sweep"]["inter_op_num_threads"]
    warmup = config["benchmark"]["warmup_iterations"]
    iterations = config["benchmark"]["timed_iterations"]

    output_root = Path("benchmark/results/day8_s1")
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "thread_sweep.csv"

    rows = []

    print("=== DAY 8 S1 THREAD SWEEP ===")
    print("ONNX Runtime:", ort.__version__)
    print("Provider: CPUExecutionProvider")
    print("Precision: FP32")
    print("Input shape:", prepared_inputs[0].shape)
    print("Warm-up:", warmup)
    print("Timed iterations:", iterations)
    print("Thread counts:", thread_counts)

    for thread_count in thread_counts:
        print(f"\n--- Testing intra-op threads: {thread_count} ---")

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = thread_count
        session_options.inter_op_num_threads = inter_op_threads

        session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

        providers = session.get_providers()
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError(f"Unexpected providers: {providers}")

        input_name = session.get_inputs()[0].name

        test_output = session.run(
            None,
            {input_name: prepared_inputs[0]},
        )[0]

        if not np.isfinite(test_output).all():
            raise RuntimeError(
                f"Non-finite output with {thread_count} threads"
            )

        def infer(batch_input):
            output = session.run(None, {input_name: batch_input})
            if not np.isfinite(output[0]).all():
                raise RuntimeError("Non-finite ONNX output")

        gc.collect()

        latencies = run(
            infer,
            prepared_inputs,
            warmup_iters=warmup,
            iters=iterations,
        )

        if len(latencies) != iterations:
            raise RuntimeError(
                f"Expected {iterations} measurements, got {len(latencies)}"
            )

        p50 = float(np.percentile(latencies, 50))
        p95 = float(np.percentile(latencies, 95))
        p99 = float(np.percentile(latencies, 99))
        fps = 1000.0 / p50

        metadata = {
            "experiment": "Day 8 S1 ONNX Runtime thread sweep",
            "intra_op_num_threads": thread_count,
            "inter_op_num_threads": inter_op_threads,
            "imgsz": 640,
            "batch": 1,
            "warmup_iterations": warmup,
            "timed_iterations": iterations,
            "runtime": "ONNX Runtime",
            "runtime_version": ort.__version__,
            "provider": providers,
            "precision": "FP32",
            "model": str(model_path),
            "model_sha256": sha256(model_path),
            "video": str(video_path),
            "preprocessing": "Ultralytics DetectionPredictor, rect=False",
            "timing_scope": "preprocessed input to ONNX inference",
            "throughput_formula": "1000 / p50_ms",
        }

        run_dir = output_root / f"threads_{thread_count}"
        paths = save(latencies, run_dir, metadata=metadata)

        rows.append({
            "intra_op_num_threads": thread_count,
            "inter_op_num_threads": inter_op_threads,
            "iterations": len(latencies),
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "fps": fps,
            "raw_csv": paths["csv"],
            "metadata_json": paths["json"],
        })

        print(
            f"PASS threads={thread_count} "
            f"p50={p50:.3f} ms "
            f"p95={p95:.3f} ms "
            f"p99={p99:.3f} ms "
            f"FPS={fps:.2f}"
        )
        print("Raw CSV:", paths["csv"])
        print("Metadata:", paths["json"])

        del session
        gc.collect()

    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nTHREAD SWEEP SUMMARY")
    print("Summary CSV:", summary_path)
    print("Configurations completed:", len(rows))
    print("DAY 8 THREAD SWEEP: PASS")


if __name__ == "__main__":
    main()
