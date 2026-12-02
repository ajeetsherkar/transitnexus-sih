from collections import defaultdict
from pathlib import Path
import time

import cv2

from benchmark.stage_timer import StageTimes
from edge.detector import Detector
from edge.events import EventEngine

from ultralytics.engine.predictor import BasePredictor
from ultralytics.models.yolo.detect import predict as detect_predict
from ultralytics.trackers.byte_tracker import BYTETracker


INPUT_VIDEO = Path("data/raw/videos/mumbra_bhiwandi_01.mp4")
WARMUP_FRAMES = 20
TIMED_FRAMES = 200

STAGES = (
    "decode",
    "preprocess",
    "inference",
    "NMS",
    "ByteTrack",
    "event_create",
)

timer = StageTimes()
current_frame = None


def instrument(target, method_name, stage_name):
    original = getattr(target, method_name)

    def measured(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            if current_frame is not None:
                current_frame[stage_name] += elapsed_ms

    setattr(target, method_name, measured)


def main():
    global current_frame

    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(INPUT_VIDEO)

    # Instrument internal Ultralytics stages.
    instrument(BasePredictor, "preprocess", "preprocess")
    instrument(BasePredictor, "inference", "inference")
    instrument(
        detect_predict.nms,
        "non_max_suppression",
        "NMS",
    )
    instrument(BYTETracker, "update", "ByteTrack")

    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {INPUT_VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = WARMUP_FRAMES + TIMED_FRAMES

    available_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if available_frames < total_frames:
        cap.release()
        raise RuntimeError(
            f"Need {total_frames} frames, found {available_frames}"
        )

    detector = Detector(image_size=480)
    event_engine = EventEngine()

    print(f"Warm-up frames: {WARMUP_FRAMES}")
    print(f"Timed frames: {TIMED_FRAMES}")
    print("Stages:", ", ".join(STAGES))

    for frame_index in range(total_frames):
        current_frame = defaultdict(float)

        # Stage 1: frame read and decode.
        start = time.perf_counter()
        ret, frame = cap.read()
        current_frame["decode"] += (
            time.perf_counter() - start
        ) * 1000

        if not ret:
            cap.release()
            raise RuntimeError(
                f"Video ended unexpectedly at frame {frame_index}"
            )

        timestamp_s = frame_index / fps if fps > 0 else 0.0

        # Stages 2–5: preprocessing, inference, NMS, ByteTrack.
        result = detector.detect(frame)

        objects = result["objects"]
        potholes = result["potholes"]

        # Stage 6: event creation/update.
        start = time.perf_counter()

        event_engine.update_potholes(
            potholes, frame, timestamp_s
        )
        event_engine.update_pedestrians(
            objects,
            frame,
            timestamp_s,
            speed_kmh=25.0,
        )

        current_frame["event_create"] += (
            time.perf_counter() - start
        ) * 1000

        # Discard warm-up measurements; retain one aggregate per frame.
        if frame_index >= WARMUP_FRAMES:
            for stage in STAGES:
                timer.t[stage].append(current_frame[stage])

        if (frame_index + 1) % 20 == 0:
            print(f"Processed {frame_index + 1}/{total_frames} frames")

    current_frame = None
    cap.release()

    print("\n========== STAGE TIMING RESULTS ==========")
    timer.report()
    timer.save_csv("benchmark/results/stage_breakdown.csv")

    for stage in STAGES:
        count = len(timer.t[stage])
        if count != TIMED_FRAMES:
            raise RuntimeError(
                f"{stage}: expected {TIMED_FRAMES} samples, got {count}"
            )

    print("\nVerified: exactly 200 timed samples per stage.")


if __name__ == "__main__":
    main()
