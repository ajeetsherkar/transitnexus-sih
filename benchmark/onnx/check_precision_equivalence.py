import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

PROJECT_ROOT = Path.home() / "transitnexus-sih"
MODEL_DIR = PROJECT_ROOT / "models" / "pothole"
VIDEO_PATH = PROJECT_ROOT / "data" / "benchmark" / "bench_clip_fixed.mp4"

FP32_PATH = MODEL_DIR / "best_benchmark.onnx"
INT8_PATH = MODEL_DIR / "best_int8.onnx"
PT_PATH = MODEL_DIR / "best.pt"

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "results" / "precision" / "equivalence"
)
FRAME_COUNT = 50
IMAGE_SIZE = 640


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frames(path, count):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    frames = []
    while len(frames) < count:
        success, frame = cap.read()
        if not success:
            break
        frames.append(frame)

    cap.release()

    if len(frames) != count:
        raise RuntimeError(
            f"Expected at least {count} frames, got {len(frames)}"
        )
    return frames


def main():
    for path in [FP32_PATH, INT8_PATH, PT_PATH, VIDEO_PATH]:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("Loading the first 50 video frames...")
    frames = load_frames(VIDEO_PATH, FRAME_COUNT)

    print("Initializing the shared Ultralytics preprocessing pipeline...")
    preprocessing_model = YOLO(str(PT_PATH))
    preprocessing_model.predict(
        source=frames[0],
        imgsz=IMAGE_SIZE,
        conf=0.25,
        iou=0.70,
        rect=False,
        device="cpu",
        verbose=False,
    )
    predictor = preprocessing_model.predictor

    if predictor is None:
        raise RuntimeError("Ultralytics predictor initialization failed")

    print("Creating CPU ONNX Runtime sessions...")
    options = ort.SessionOptions()
    fp32_session = ort.InferenceSession(
        str(FP32_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    int8_session = ort.InferenceSession(
        str(INT8_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    for name, session in [
        ("FP32", fp32_session),
        ("INT8", int8_session),
    ]:
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError(
                f"{name} unexpected providers: {session.get_providers()}"
            )

    fp32_input = fp32_session.get_inputs()[0].name
    fp32_output = fp32_session.get_outputs()[0].name
    int8_input = int8_session.get_inputs()[0].name
    int8_output = int8_session.get_outputs()[0].name

    rows = []
    all_abs_differences = []
    all_fp32_values = []
    all_int8_values = []

    print("Comparing raw outputs on identical preprocessed inputs...")

    for index, frame in enumerate(frames, start=1):
        tensor = predictor.preprocess([frame])
        input_array = np.ascontiguousarray(
            tensor.cpu().numpy(), dtype=np.float32
        )

        fp32_result = fp32_session.run(
            [fp32_output], {fp32_input: input_array}
        )[0]
        int8_result = int8_session.run(
            [int8_output], {int8_input: input_array}
        )[0]

        if fp32_result.shape != int8_result.shape:
            raise RuntimeError(
                f"Output shape mismatch on frame {index}: "
                f"{fp32_result.shape} vs {int8_result.shape}"
            )

        if not (
            np.isfinite(fp32_result).all()
            and np.isfinite(int8_result).all()
        ):
            raise RuntimeError(f"Non-finite output on frame {index}")

        difference = np.abs(
            fp32_result.astype(np.float64)
            - int8_result.astype(np.float64)
        )

        rows.append({
            "frame": index,
            "max_absolute_difference": float(difference.max()),
            "mean_absolute_difference": float(difference.mean()),
            "rmse": float(np.sqrt(np.mean(difference ** 2))),
        })

        all_abs_differences.append(difference.ravel())
        all_fp32_values.append(fp32_result.astype(np.float64).ravel())
        all_int8_values.append(int8_result.astype(np.float64).ravel())

        if index % 10 == 0:
            print(f"Compared {index}/{FRAME_COUNT} frames")

    differences = np.concatenate(all_abs_differences)
    fp32_values = np.concatenate(all_fp32_values)
    int8_values = np.concatenate(all_int8_values)

    denominator = np.linalg.norm(fp32_values) * np.linalg.norm(int8_values)
    cosine_similarity = (
        float(np.dot(fp32_values, int8_values) / denominator)
        if denominator > 0 else None
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / f"{timestamp}_per_frame.csv"
    json_path = OUTPUT_DIR / f"{timestamp}_summary.json"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "timestamp": timestamp,
        "comparison": "FP32 versus INT8 raw ONNX outputs",
        "frames_compared": FRAME_COUNT,
        "frame_selection": "First 50 frames of fixed benchmark video",
        "image_size": IMAGE_SIZE,
        "provider": "CPUExecutionProvider",
        "preprocessing": "Same Ultralytics predictor and FP32 input tensor",
        "output_shape": list(fp32_result.shape),
        "aggregate": {
            "max_absolute_difference": float(differences.max()),
            "mean_absolute_difference": float(differences.mean()),
            "rmse": float(np.sqrt(np.mean(differences ** 2))),
            "cosine_similarity": cosine_similarity,
        },
        "models": {
            "fp32": {
                "path": str(FP32_PATH),
                "sha256": sha256_file(FP32_PATH),
            },
            "int8": {
                "path": str(INT8_PATH),
                "sha256": sha256_file(INT8_PATH),
            },
        },
        "note": (
            "Raw numerical output comparison only. "
            "This does not establish detection accuracy or mAP."
        ),
    }

    with open(json_path, "w") as file:
        json.dump(summary, file, indent=2)

    print("\n========== EQUIVALENCE RESULTS ==========")
    print(json.dumps(summary["aggregate"], indent=2))
    print("\nSaved CSV:", csv_path)
    print("Saved JSON:", json_path)


if __name__ == "__main__":
    main()
