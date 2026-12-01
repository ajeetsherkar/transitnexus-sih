import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

BENCHMARK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_DIR))

from bench_harness import run, save


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_video(video_path, expected_frames=200):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frames = []
    while True:
        success, frame = cap.read()
        if not success:
            break
        frames.append(frame)

    cap.release()

    if len(frames) != expected_frames:
        raise RuntimeError(
            f"Expected {expected_frames} frames, got {len(frames)}"
        )

    return frames


def main():
    parser = argparse.ArgumentParser(
        description="TransitNexus FP32 vs INT8 ONNX benchmark"
    )
    parser.add_argument(
        "--precision", choices=["fp32", "int8"], required=True
    )
    parser.add_argument(
        "--mode",
        choices=["model-only", "end-to-end"],
        required=True,
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.home() / "transitnexus-sih",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--launch-id", default="launch1")
    args = parser.parse_args()

    if args.batch != 1:
        parser.error("This benchmark supports batch size 1 only")
    if args.imgsz <= 0 or args.iters <= 0 or args.warmup < 0:
        parser.error("Invalid benchmark settings")
    if not args.launch_id.replace("-", "").replace("_", "").isalnum():
        parser.error("Invalid launch-id")

    project_root = args.project_root.expanduser().resolve()
    model_name = (
        "best_benchmark.onnx"
        if args.precision == "fp32"
        else "best_int8.onnx"
    )
    onnx_path = project_root / "models" / "pothole" / model_name
    pt_path = project_root / "models/pothole/best.pt"
    video_path = project_root / "data/benchmark/bench_clip_fixed.mp4"

    for path in [onnx_path, pt_path, video_path]:
        if not path.is_file():
            raise FileNotFoundError(path)

    print("========== BENCHMARK CONFIGURATION ==========")
    print("Precision:", args.precision.upper())
    print("Mode:", args.mode)
    print("Provider: CPUExecutionProvider")
    print("Image size:", args.imgsz)
    print("Batch size:", args.batch)
    print("Warm-up iterations:", args.warmup)
    print("Timed iterations:", args.iters)
    print("Model:", onnx_path)

    frames = read_video(video_path)
    print("Decoded video frames:", len(frames))
    print("Frame shape:", frames[0].shape)

    preprocessing_model = YOLO(str(pt_path))
    preprocessing_model.predict(
        source=frames[0],
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        rect=False,
        device="cpu",
        verbose=False,
    )
    predictor = preprocessing_model.predictor
    if predictor is None:
        raise RuntimeError("Ultralytics predictor initialization failed")

    session_options = ort.SessionOptions()
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected ONNX providers: {providers}")

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print("ONNX Runtime:", ort.__version__)
    print("Active providers:", providers)
    print("Input:", input_name, session.get_inputs()[0].shape)
    print("Output:", output_name, session.get_outputs()[0].shape)

    preprocessed_inputs = []
    for frame in frames:
        tensor = predictor.preprocess([frame])
        preprocessed_inputs.append(
            np.ascontiguousarray(tensor.cpu().numpy(), dtype=np.float32)
        )

    def fn_model_only(input_array):
        return session.run([output_name], {input_name: input_array})[0]

    def fn_end_to_end(frame):
        tensor = predictor.preprocess([frame])
        input_array = np.ascontiguousarray(
            tensor.cpu().numpy(), dtype=np.float32
        )
        raw_output = session.run(
            [output_name], {input_name: input_array}
        )[0]
        prediction = torch.from_numpy(raw_output)
        return non_max_suppression(
            prediction,
            conf_thres=args.conf,
            iou_thres=args.iou,
            classes=None,
            agnostic=False,
            multi_label=False,
            max_det=300,
            nc=1,
            end2end=False,
        )

    if args.mode == "model-only":
        benchmark_function = fn_model_only
        benchmark_inputs = preprocessed_inputs
        scope = "preprocessed_numpy_tensor_to_onnx_raw_predictions"
    else:
        benchmark_function = fn_end_to_end
        benchmark_inputs = frames
        scope = "BGR_frame_to_preprocessing_onnx_inference_and_NMS"

    print("Measurement scope:", scope)
    latencies = run(
        benchmark_function,
        benchmark_inputs,
        warmup_iters=args.warmup,
        iters=args.iters,
    )

    metadata = {
        "mode": args.mode,
        "measurement_scope": scope,
        "runtime": "onnxruntime",
        "onnxruntime_version": ort.__version__,
        "providers": providers,
        "device": "cpu",
        "precision": args.precision,
        "imgsz": args.imgsz,
        "rect": False,
        "batch": args.batch,
        "warmup_iters": args.warmup,
        "timed_iters": args.iters,
        "confidence": args.conf,
        "nms_iou": args.iou,
        "max_det": 300,
        "class_agnostic_nms": False,
        "multi_label": False,
        "video_frames": len(frames),
        "video_shape": list(frames[0].shape),
        "onnx_model_path": str(onnx_path),
        "onnx_model_sha256": sha256_file(onnx_path),
        "pytorch_model_path": str(pt_path),
        "pytorch_model_sha256": sha256_file(pt_path),
        "onnx_input_name": input_name,
        "onnx_output_name": output_name,
        "onnx_input_shape": session.get_inputs()[0].shape,
        "onnx_output_shape": session.get_outputs()[0].shape,
        "note": (
            "CPUExecutionProvider explicitly selected. Model-only measures "
            "preprocessed FP32 NumPy input to raw ONNX predictions. "
            "End-to-end includes preprocessing, ONNX inference, tensor "
            "conversion and NMS. Model loading, video decoding and warm-up "
            "are excluded from timed measurements. ORT default thread "
            "configuration is used."
        ),
    }

    output_dir = (
        BENCHMARK_DIR / "results" / "precision"
        / args.precision / args.mode.replace("-", "_") / args.launch_id
    )
    paths = save(latencies, output_dir, metadata)

    print("\n========== BENCHMARK SUMMARY ==========")
    print("Iterations:", len(latencies))
    print(f"Mean: {np.mean(latencies):.3f} ms")
    print(f"Median: {np.median(latencies):.3f} ms")
    print(f"P95: {np.percentile(latencies, 95):.3f} ms")
    print(f"P99: {np.percentile(latencies, 99):.3f} ms")
    print("CSV:", paths["csv"])
    print("JSON:", paths["json"])
    print("PRECISION BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()
