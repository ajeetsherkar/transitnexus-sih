import csv
from pathlib import Path

import matplotlib.pyplot as plt


csv_path = Path("benchmark/results/stage_breakdown.csv")
output_path = Path("benchmark/figures/stage_breakdown.png")

with csv_path.open(newline="") as file:
    rows = list(csv.DictReader(file))

if len(rows) != 6:
    raise ValueError(f"Expected 6 stages, found {len(rows)}")

stages = [row["stage"] for row in rows]
means = [float(row["mean_ms"]) for row in rows]

fig, ax = plt.subplots(figsize=(11, 3.5))

left = 0.0
for stage, mean in zip(stages, means):
    ax.barh(
        ["Mean stage time"],
        [mean],
        left=left,
        label=f"{stage}: {mean:.3f} ms",
    )
    if mean >= 1.0:
        ax.text(
            left + mean / 2,
            0,
            f"{mean:.2f} ms",
            ha="center",
            va="center",
        )
    left += mean

ax.set_xlabel("Mean time per video frame (ms)")
ax.set_title("TransitNexus — Stage-wise Processing Time")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3)
ax.grid(axis="x", alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path, dpi=200, bbox_inches="tight")
plt.close(fig)

print(f"Figure saved: {output_path}")
print(f"Total measured stage time: {sum(means):.4f} ms/frame")
