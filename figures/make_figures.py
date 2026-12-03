#!/usr/bin/env python3
"""Generate the five Day 11 benchmark figures without overwriting existing plots."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmark" / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

OUTPUTS = [
    "F1_latency_percentiles_final_v2.png",
    "F2_speedup_bootstrap_final_v2.png",
    "F3_stage_breakdown_final_v2.png",
    "F4_accuracy_vs_latency_final_v2.png",
    "F5_thread_scaling_final_v2.png",
]

for name in OUTPUTS:
    if (FIGURES / name).exists():
        raise FileExistsError(f"Refusing to overwrite existing figure: {name}")


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_latencies(path):
    rows = read_csv(path)
    values = np.array([float(row["latency_ms"]) for row in rows], dtype=float)
    if len(values) == 0:
        raise ValueError(f"No latency observations in {path}")
    return values


def percentile_summary(values):
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def bootstrap_speedup(torch_values, ort_values, seed, iterations=5000):
    """Bootstrap independent within-launch samples; ratio = Torch median / ORT median."""
    rng = np.random.default_rng(seed)
    torch_draws = rng.choice(
        torch_values, size=(iterations, len(torch_values)), replace=True
    )
    ort_draws = rng.choice(
        ort_values, size=(iterations, len(ort_values)), replace=True
    )
    torch_medians = np.median(torch_draws, axis=1)
    ort_medians = np.median(ort_draws, axis=1)
    ratios = torch_medians / ort_medians
    point = float(np.median(torch_values) / np.median(ort_values))
    low, high = np.percentile(ratios, [2.5, 97.5])
    return point, float(low), float(high)


# Raw latency runs: each launch remains a separate observation group.
runs = {
    "Model-only": {
        "PyTorch": [
            RESULTS / "pytorch_baseline/model_only/model-only-run-1/20261126_120013_latency.csv",
            RESULTS / "pytorch_baseline/model_only/model-only-run-2/20261126_120117_latency.csv",
        ],
        "ONNX Runtime": [
            ROOT / "project-studies/transitnexus/benchmark/results/ort_fp32/model_only/launch1/20261127_223702_latency.csv",
            ROOT / "project-studies/transitnexus/benchmark/results/ort_fp32/model_only/launch2/20261127_223837_latency.csv",
        ],
    },
    "End-to-end": {
        "PyTorch": [
            RESULTS / "pytorch_baseline/end_to_end/end-to-end-run-1/20261126_120207_latency.csv",
        ],
        "ONNX Runtime": [
            ROOT / "project-studies/transitnexus/benchmark/results/ort_fp32/end_to_end/launch1/20261127_223746_latency.csv",
            ROOT / "project-studies/transitnexus/benchmark/results/ort_fp32/end_to_end/launch2/20261127_223927_latency.csv",
        ],
    },
}

data = {
    scope: {
        runtime: [read_latencies(path) for path in paths]
        for runtime, paths in runtime_paths.items()
    }
    for scope, runtime_paths in runs.items()
}


# F1 — Grouped latency percentile bars with within-launch bootstrap intervals.

def bootstrap_percentile_ci(values, percentile, seed, iterations=5000):
    """95% bootstrap interval for a percentile within one launch."""
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        values, size=(iterations, len(values)), replace=True
    )
    estimates = np.percentile(draws, percentile, axis=1)
    return np.percentile(estimates, [2.5, 97.5])


fig, axes = plt.subplots(1, 2, figsize=(14, 6))

percentiles = [("p50", 50), ("p95", 95), ("p99", 99)]
bar_width = 0.22
bootstrap_seed = 20261203

for ax, (scope, runtime_data) in zip(axes, data.items()):
    categories = []
    summaries = []

    for runtime in ["PyTorch", "ONNX Runtime"]:
        for run_index, values in enumerate(runtime_data[runtime], start=1):
            categories.append(f"{runtime}\nRun {run_index}")
            summaries.append((values, percentile_summary(values)))

    x = np.arange(len(categories))

    for j, (metric, percentile) in enumerate(percentiles):
        offsets = x + (j - 1) * bar_width
        heights = []
        lower_errors = []
        upper_errors = []

        for run_index, (values, summary) in enumerate(summaries):
            estimate = summary[metric]
            low, high = bootstrap_percentile_ci(
                values,
                percentile,
                bootstrap_seed + j * 100 + run_index,
            )
            heights.append(estimate)
            lower_errors.append(max(0.0, estimate - low))
            upper_errors.append(max(0.0, high - estimate))

        ax.bar(offsets, heights, bar_width, label=metric)
        ax.errorbar(
            offsets,
            heights,
            yerr=[lower_errors, upper_errors],
            fmt="none",
            ecolor="black",
            elinewidth=0.9,
            capsize=2,
        )

    ax.set_title(scope)
    ax.set_ylabel("Latency (ms)")
    ax.set_xticks(x, categories, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(title="Percentile")

fig.suptitle("F1. Latency percentiles by individual launch")
fig.text(
    0.5, 0.01,
    "Error bars: 95% within-launch bootstrap intervals (5,000 resamples), "
    "not between-launch uncertainty. n=200 observations per launch; "
    "launch counts are unequal. Hardware: ARM CPU (8 cores), 8 GB RAM, "
    "macOS 26.5.2.",
    ha="center", fontsize=8, wrap=True,
)
fig.tight_layout(rect=[0, 0.08, 1, 0.92])
fig.savefig(FIGURES / OUTPUTS[0], dpi=180, bbox_inches="tight")
plt.close(fig)


# F2 — Within-launch bootstrap speed-up estimates.
# Pair runs by launch index where possible. End-to-end has one PyTorch launch,
# so both ONNX launches are compared independently with that same PyTorch launch.
comparisons = []
seed = 20261203
for scope, runtime_data in data.items():
    torch_runs = runtime_data["PyTorch"]
    ort_runs = runtime_data["ONNX Runtime"]
    for index, ort_values in enumerate(ort_runs):
        torch_values = torch_runs[min(index, len(torch_runs) - 1)]
        point, low, high = bootstrap_speedup(
            torch_values, ort_values, seed + len(comparisons)
        )
        comparisons.append(
            (f"{scope}\nORT launch {index + 1}", point, low, high)
        )

fig, ax = plt.subplots(figsize=(10, 5.5))
y = np.arange(len(comparisons))
points = np.array([item[1] for item in comparisons])
lows = np.array([item[2] for item in comparisons])
highs = np.array([item[3] for item in comparisons])
ax.errorbar(
    points, y,
    xerr=[points - lows, highs - points],
    fmt="o", capsize=4, markersize=7,
)
ax.axvline(1.0, linestyle="--", linewidth=1, color="grey")
ax.set_yticks(y, [item[0] for item in comparisons])
ax.set_xlabel("Observed speed-up (PyTorch median / ONNX median)")
ax.set_title("F2. Within-launch bootstrap intervals for median-latency ratios")
ax.grid(axis="x", alpha=0.25)
ax.invert_yaxis()
fig.text(
    0.5, 0.01,
    "95% measurement-level bootstrap intervals; not between-launch uncertainty. "
    "Ratios are descriptive, not causal: input representation, thread settings "
    "and code revisions are not fully matched. n=200 observations per launch; "
    "launch counts are unequal. Hardware: ARM CPU (8 cores), 8 GB RAM, "
    "macOS 26.5.2.",
    ha="center", fontsize=8, wrap=True,
)
fig.tight_layout(rect=[0, 0.09, 1, 1])
fig.savefig(FIGURES / OUTPUTS[1], dpi=180, bbox_inches="tight")
plt.close(fig)


# F3 — Stacked pipeline stage breakdown using measured mean-time shares.
stage_rows = read_csv(RESULTS / "stage_breakdown.csv")
stage_names = [row["stage"] for row in stage_rows]
means = np.array([float(row["mean_ms"]) for row in stage_rows])
shares = np.array([float(row["share_pct"]) for row in stage_rows])
samples = [int(row["samples"]) for row in stage_rows]

fig, ax = plt.subplots(figsize=(11, 4.5))
left = 0.0
for name, share, mean in zip(stage_names, shares, means):
    ax.barh([0], [share], left=left, label=f"{name}: {mean:.3f} ms")
    if share >= 3:
        ax.text(left + share / 2, 0, f"{share:.1f}%", ha="center", va="center", fontsize=8)
    left += share

ax.set_xlim(0, 100)
ax.set_yticks([])
ax.set_xlabel("Share of total mean pipeline latency (%)")
ax.set_title("F3. Stacked pipeline stage breakdown")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
ax.grid(axis="x", alpha=0.2)
fig.text(
    0.5, 0.01,
    f"Mean total: {means.sum():.3f} ms/frame. Samples per stage: "
    f"{min(samples)}–{max(samples)} (n=200 per stage). Hardware: ARM CPU "
    "(8 cores), 8 GB RAM, macOS 26.5.2. Two-model pipeline, 1280×720 source, "
    "detector size 480; not directly comparable to Day 10 single-model inference.",
    ha="center", fontsize=8,
)
fig.tight_layout(rect=[0, 0.12, 1, 1])
fig.savefig(FIGURES / OUTPUTS[2], dpi=180, bbox_inches="tight")
plt.close(fig)


# F4 — Validated FP32 accuracy versus latency. Exclude failed INT8 validation.
accuracy_rows = read_csv(RESULTS / "accuracy_vs_latency.csv")
valid_rows = [
    row for row in accuracy_rows
    if row["precision"].lower() == "fp32"
    and float(row["validation_images"]) > 0
]
fig, ax = plt.subplots(figsize=(9, 6))
for runtime, marker in [("pytorch", "o"), ("onnx runtime", "s")]:
    selected = [
        row for row in valid_rows
        if " ".join(row["runtime"].lower().split()) == runtime
    ]
    xs = [float(row["p50_ms"]) for row in selected]
    ys = [float(row["map50_95"]) for row in selected]
    ax.scatter(xs, ys, marker=marker, s=75, label=runtime.upper())
    for row, x, y_value in zip(selected, xs, ys):
        ax.annotate(
            f'{row["imgsz"]}',
            (x, y_value),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
ax.set_xlabel("Median latency (ms)")
ax.set_ylabel("mAP@50–95")
ax.set_title("F4. Accuracy versus latency — validated FP32 configurations")
ax.legend(title="Runtime")
ax.grid(alpha=0.25)
fig.text(
    0.5, 0.01,
    "n=260 validation images, 573 ground-truth instances; latency n=200 per "
    "configuration. Hardware: ARM CPU (8 cores), 8 GB RAM, macOS 26.5.2. "
    "INT8 is excluded because its validation failed; its recorded zero metrics "
    "are not treated as valid accuracy.",
    ha="center", fontsize=8,
)
fig.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig(FIGURES / OUTPUTS[3], dpi=180, bbox_inches="tight")
plt.close(fig)


# F5 — ORT thread scaling with a fitted illustrative Amdahl curve.
thread_rows = read_csv(RESULTS / "day8_s1/thread_sweep.csv")
thread_rows.sort(key=lambda row: int(row["intra_op_num_threads"]))
threads = np.array([int(row["intra_op_num_threads"]) for row in thread_rows])
p50 = np.array([float(row["p50_ms"]) for row in thread_rows])
p95 = np.array([float(row["p95_ms"]) for row in thread_rows])
fps = np.array([float(row["fps"]) for row in thread_rows])

# Fit the serial fraction by least squares to the measured p50 latency curve.
# This is an illustrative model fit, not a measured performance prediction.
serial_candidates = np.linspace(0.0, 1.0, 10001)
best_serial = min(
    serial_candidates,
    key=lambda serial: np.sum(
        (p50 - p50[0] * (serial + (1 - serial) / threads)) ** 2
    ),
)
smooth_threads = np.linspace(1, max(threads), 200)
fitted_p50 = p50[0] * (
    best_serial + (1 - best_serial) / smooth_threads
)

fig, ax1 = plt.subplots(figsize=(9, 5.5))
ax1.plot(threads, p50, marker="o", label="Measured p50")
ax1.plot(threads, p95, marker="s", label="Measured p95")
ax1.plot(
    smooth_threads, fitted_p50, linestyle=":", linewidth=2,
    label=f"Fitted Amdahl illustration (serial fraction={best_serial:.3f})",
)
ax1.set_xlabel("ONNX Runtime intra-op threads")
ax1.set_ylabel("Latency (ms)")
ax1.set_xticks(threads)
ax1.grid(alpha=0.25)

ax2 = ax1.twinx()
ax2.plot(threads, fps, marker="^", linestyle="--", label="Measured FPS")
ax2.set_ylabel("FPS (reported)")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=8)
ax1.set_title("F5. ONNX Runtime thread scaling")
fig.text(
    0.5, 0.01,
    "640px FP32, CPUExecutionProvider, batch 1, inter-op threads = 1; "
    "n=200 observations per setting. Hardware: ARM CPU (8 cores), 8 GB RAM, "
    "macOS 26.5.2. Dotted Amdahl curve is fitted/illustrative, "
    "not measured. One run per thread setting.",
    ha="center", fontsize=8,
)
fig.tight_layout(rect=[0, 0.07, 1, 1])
fig.savefig(FIGURES / OUTPUTS[4], dpi=180, bbox_inches="tight")
plt.close(fig)


print("Generated figures:")
for name in OUTPUTS:
    path = FIGURES / name
    print(f"{path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")
