import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import psutil
from ultralytics import YOLO


CONFIG_PATH = Path("benchmark/config/day7_s1_sweep.json")
SAMPLE_INTERVAL_SECONDS = 0.01


class RSSSampler:
    def __init__(self, process):
        self.process = process
        self.baseline = process.memory_info().rss
        self.peak = self.baseline
        self.running = False
        self.thread = None

    def _sample(self):
        while self.running:
            try:
                current = self.process.memory_info().rss
                self.peak = max(self.peak, current)
            except psutil.Error:
                pass
            time.sleep(SAMPLE_INTERVAL_SECONDS)

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)

    def result_mb(self):
        return {
            "baseline_rss_mb": self.baseline / (1024 ** 2),
            "peak_rss_mb": self.peak / (1024 ** 2),
            "peak_rss_delta_mb": (self.peak - self.baseline) / (1024 ** 2),
            "sampling_interval_ms": SAMPLE_INTERVAL_SECONDS * 1000,
            "measurement": "Python process RSS",
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["resolution", "batch"], required=True)
    args = parser.parse_args()

    config = json.loads(CONFIG_PATH.read_text())
    model_path = Path(config["runtime"]["model"])
    video_path = Path(config["input"]["video"])

    if args.kind == "resolution":
        imgsz, batch_size = 960, 1
    else:
        imgsz, batch_size = 640, 8

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    for _ in range(batch_size):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if len(frames) != batch_size:
        raise SystemExit("FAIL: Insufficient video frames")

    model = YOLO("models/pothole/best.pt")
    model.predict(
        source=frames[0],
        imgsz=imgsz,
        rect=False,
        device="cpu",
        verbose=False,
    )
    predictor = model.predictor
    predictor.imgsz = [imgsz, imgsz]

    tensor = predictor.preprocess(frames)
    input_array = tensor.cpu().numpy()

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name

    if session.get_providers()[0] != "CPUExecutionProvider":
        raise SystemExit("FAIL: Unexpected execution provider")

    def infer():
        output = session.run(None, {input_name: input_array})[0]
        if not np.isfinite(output).all():
            raise RuntimeError("Non-finite inference output")

    process = psutil.Process()
    sampler = RSSSampler(process)

    sampler.start()
    try:
        for _ in range(config["benchmark"]["warmup_iterations"]):
            infer()

        for _ in range(config["benchmark"]["timed_iterations"]):
            infer()
    finally:
        sampler.stop()

    memory = sampler.result_mb()

    result = {
        "experiment": "Day 7 S1 peak RSS",
        "kind": args.kind,
        "imgsz": imgsz,
        "batch": batch_size,
        "warmup_iterations": config["benchmark"]["warmup_iterations"],
        "timed_iterations": config["benchmark"]["timed_iterations"],
        "runtime": "ONNX Runtime",
        "runtime_version": ort.__version__,
        "provider": session.get_providers(),
        "precision": "FP32",
        "memory": memory,
        "notes": [
            "Fresh process per configuration.",
            "RSS sampled during warm-up and timed inference.",
            "Preprocessing and model/session initialization occur before baseline.",
            "Peak RSS includes Python, model and ONNX Runtime process memory."
        ]
    }

    output_dir = Path("benchmark/results/day7_memory")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.kind}_rss.json"

    if output_path.exists():
        raise SystemExit(f"FAIL: Refusing to overwrite {output_path}")

    output_path.write_text(json.dumps(result, indent=2) + "\n")

    print("=== PEAK RSS RESULT ===")
    print(json.dumps(result, indent=2))
    print("Saved:", output_path)
    print("\nPEAK RSS MEASUREMENT: PASS")


if __name__ == "__main__":
    main()
