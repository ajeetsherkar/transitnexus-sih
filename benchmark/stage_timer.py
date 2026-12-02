import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


class StageTimes:
    def __init__(self):
        self.t = defaultdict(list)

    def stage(self, name):
        return _Stage(self, name)

    def report(self):
        total = sum(np.mean(v) for v in self.t.values())
        for name, values in self.t.items():
            print(
                f"{name:12s} mean={np.mean(values):7.2f} ms "
                f"p95={np.percentile(values, 95):7.2f} ms "
                f"share={100 * np.mean(values) / total:5.1f}%"
            )

    def save_csv(self, output_path):
        total = sum(np.mean(v) for v in self.t.values())
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "stage",
                "samples",
                "mean_ms",
                "p95_ms",
                "share_pct",
            ])

            for name, values in self.t.items():
                mean_ms = float(np.mean(values))
                p95_ms = float(np.percentile(values, 95))
                share_pct = 100 * mean_ms / total if total else 0.0

                writer.writerow([
                    name,
                    len(values),
                    f"{mean_ms:.4f}",
                    f"{p95_ms:.4f}",
                    f"{share_pct:.2f}",
                ])

        print(f"CSV saved: {output_path}")


class _Stage:
    def __init__(self, parent, name):
        self.p, self.n = parent, name

    def __enter__(self):
        self.t0 = time.perf_counter()

    def __exit__(self, *a):
        self.p.t[self.n].append(
            (time.perf_counter() - self.t0) * 1000
        )
