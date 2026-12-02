import csv
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "research/benchmark/transitnexus-s1"
sys.path.insert(0, str(HARNESS))

from bench_harness import run, save

PT_PATH = ROOT / "models/pothole/best.pt"
ORT_FP32_PATH = ROOT / "models/pothole/day7_dynamic_export/best.onnx"
ORT_INT8_PATH = ROOT / "models/pothole/best_int8.onnx"
VIDEO_PATH = ROOT / "data/benchmark/bench_clip_fixed.mp4"

OUTPUT_DIR = ROOT / "benchmark/results/day10_latency"
SUMMARY_PATH = OUTPUT_DIR / "day10_latency_summary.csv"

RESOLUTIONS = [320, 480, 640]
WARMUP = 20
ITERS = 200
FRAME_COUNT = 8


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frames():
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    frames = []
    for _ in range(FRAME_COUNT):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)

    cap.release()

    if len(frames) != FRAME_COUNT:
        raise RuntimeError(
            f"Expected {FRAME_COUNT} frames, got {len(frames)}"
        )
    return frames


def main():
    for path in [PT_PATH, ORT_FP32_PATH, ORT_INT8_PATH, VIDEO_PATH]:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("Loading fixed benchmark frames...")
    frames = load_frames()

    print("Loading PyTorch model and preprocessing pipeline...")
    yolo = YOLO(str(PT_PATH))
    yolo.model.eval()

    yolo.predict(
        source=frames[0],
        imgsz=640,
        rect=False,
        device="cpu",
        verbose=False,
    )
    predictor = yolo.predictor

    if predictor is None:
        raise RuntimeError("Ultralytics predictor initialization failed")

    print("Loading ONNX Runtime sessions...")
    fp32_session = ort.InferenceSession(
        str(ORT_FP32_PATH),
        providers=["CPUExecutionProvider"],
    )
    int8_session = ort.InferenceSession(
        str(ORT_INT8_PATH),
        providers=["CPUExecutionProvider"],
    )

    for name, session in [
        ("ORT FP32", fp32_session),
        ("ORT INT8", int8_session),
    ]:
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError(
                f"{name}: unexpected providers {session.get_providers()}"
            )

    fp32_input = fp32_session.get_inputs()[0].name
    int8_input = int8_session.get_inputs()[0].name

    rows = []

    configurations = [
        ("PyTorch FP32", "pytorch", "fp32", PT_PATH),
        ("ORT FP32", "onnxruntime", "fp32", ORT_FP32_PATH),
    ]

    for size in RESOLUTIONS:
        print(f"\n===== RESOLUTION {size} =====")
        predictor.imgsz = [size, size]

        tensors = []
        arrays = []

        for frame in frames:
            tensor = predictor.preprocess([frame]).cpu().float()
            array = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)

            expected = (1, 3, size, size)
            if array.shape != expected:
                raise RuntimeError(
                    f"Expected input {expected}, got {array.shape}"
                )

            tensors.append(tensor)
            arrays.append(array)

        def pytorch_infer(tensor):
            with torch.inference_mode():
                output = yolo.model(tensor)
                predictions = output[0]
            if not torch.isfinite(predictions).all():
                raise RuntimeError("Non-finite PyTorch predictions")

        def ort_fp32_infer(array):
            output = fp32_session.run(
                None, {fp32_input: array}
            )[0]
            if not np.isfinite(output).all():
                raise RuntimeError("Non-finite ORT FP32 predictions")

        with torch.inference_mode():
            pt_check = yolo.model(tensors[0])[0].cpu().numpy()

        ort_check = fp32_session.run(
            None, {fp32_input: arrays[0]}
        )[0]

        if pt_check.shape != ort_check.shape:
            raise RuntimeError(
                f"PyTorch/ORT shape mismatch at {size}: "
                f"{pt_check.shape} vs {ort_check.shape}"
            )

        if not np.isfinite(pt_check).all():
            raise RuntimeError("Non-finite PyTorch validation output")

        if not np.isfinite(ort_check).all():
            raise RuntimeError("Non-finite ORT FP32 validation output")

        for label, runtime, precision, model_path, fn, inputs in [
            (
                "PyTorch FP32",
                "pytorch",
                "fp32",
                PT_PATH,
                pytorch_infer,
                tensors,
            ),
            (
                "ORT FP32",
                "onnxruntime",
                "fp32",
                ORT_FP32_PATH,
                ort_fp32_infer,
                arrays,
            ),
        ]:
            print(f"Benchmarking {label} at {size}...")
            latencies = run(
                fn,
                inputs,
                warmup_iters=WARMUP,
                iters=ITERS,
            )

            metadata = {
                "experiment": "Day 10 accuracy-latency benchmark",
                "configuration": label,
                "runtime": runtime,
                "precision": precision,
                "device": "CPU",
                "provider": (
                    ["CPUExecutionProvider"]
                    if runtime == "onnxruntime"
                    else "CPU"
                ),
                "imgsz": size,
                "batch": 1,
                "warmup_iterations": WARMUP,
                "timed_iterations": ITERS,
                "input_frames": FRAME_COUNT,
                "input_video": str(VIDEO_PATH),
                "timing_scope": (
                    "preprocessed FP32 input tensor to raw model predictions"
                ),
                "model_path": str(model_path),
                "model_sha256": sha256(model_path),
                "note": (
                    "Preprocessing and model loading excluded. "
                    "PyTorch tuple element 0 and ONNX raw output timed."
                ),
            }

            output_dir = OUTPUT_DIR / f"{runtime}_{precision}" / f"imgsz_{size}"
            paths = save(latencies, output_dir, metadata)

            p50 = float(np.percentile(latencies, 50))
            p95 = float(np.percentile(latencies, 95))
            fps_equivalent = 1000.0 / p50

            rows.append({
                "configuration": label,
                "runtime": runtime,
                "precision": precision,
                "imgsz": size,
                "p50_ms": p50,
                "p95_ms": p95,
                "fps_from_p50": fps_equivalent,
                "iterations": len(latencies),
                "measurement_scope": (
                    "preprocessed input to raw predictions"
                ),
                "raw_latency_csv": paths["csv"],
                "metadata_json": paths["json"],
            })

            print(
                f"PASS {label} {size}: "
                f"p50={p50:.3f} ms, p95={p95:.3f} ms, "
                f"FPS-equivalent={fps_equivalent:.2f}"
            )

    print("\n===== ORT INT8 AT 640 =====")
    predictor.imgsz = [640, 640]
    int8_arrays = []

    for frame in frames:
        tensor = predictor.preprocess([frame]).cpu().float()
        array = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)
        if array.shape != (1, 3, 640, 640):
            raise RuntimeError(f"Unexpected INT8 input shape: {array.shape}")
        int8_arrays.append(array)

    def int8_infer(array):
        output = int8_session.run(None, {int8_input: array})[0]
        if not np.isfinite(output).all():
            raise RuntimeError("Non-finite ORT INT8 predictions")

    int8_check = int8_session.run(
        None, {int8_input: int8_arrays[0]}
    )[0]

    if not np.isfinite(int8_check).all():
        raise RuntimeError("Non-finite ORT INT8 validation output")

    latencies = run(
        int8_infer,
        int8_arrays,
        warmup_iters=WARMUP,
        iters=ITERS,
    )

    metadata = {
        "experiment": "Day 10 accuracy-latency benchmark",
        "configuration": "ORT INT8",
        "runtime": "onnxruntime",
        "precision": "int8",
        "device": "CPU",
        "provider": ["CPUExecutionProvider"],
        "imgsz": 640,
        "batch": 1,
        "warmup_iterations": WARMUP,
        "timed_iterations": ITERS,
        "input_frames": FRAME_COUNT,
        "input_video": str(VIDEO_PATH),
        "timing_scope": (
            "preprocessed FP32 input tensor to raw model predictions"
        ),
        "model_path": str(ORT_INT8_PATH),
        "model_sha256": sha256(ORT_INT8_PATH),
        "accuracy_status": "FAILED: Day 10 validation mAP50 = 0",
        "note": (
            "Latency recorded for completeness only. "
            "This configuration failed accuracy validation."
        ),
    }

    output_dir = OUTPUT_DIR / "onnxruntime_int8" / "imgsz_640"
    paths = save(latencies, output_dir, metadata)

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    fps_equivalent = 1000.0 / p50

    rows.append({
        "configuration": "ORT INT8",
        "runtime": "onnxruntime",
        "precision": "int8",
        "imgsz": 640,
        "p50_ms": p50,
        "p95_ms": p95,
        "fps_from_p50": fps_equivalent,
        "iterations": len(latencies),
        "measurement_scope": "preprocessed input to raw predictions",
        "raw_latency_csv": paths["csv"],
        "metadata_json": paths["json"],
    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n===== DAY 10 LATENCY SWEEP COMPLETE =====")
    print("Configurations:", len(rows))
    print("Summary:", SUMMARY_PATH)
    print("FPS is calculated as 1000 / p50_ms; it is not measured stream throughput.")


if __name__ == "__main__":
    main()
