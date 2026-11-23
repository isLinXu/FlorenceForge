"""Plot all prespecified comparisons with the base checkpoint on the two holdouts."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

case = Path(__file__).resolve().parent
tasks = json.loads((case / "metrics.json").read_text())["comparisons"]
joint = json.loads((case / "joint_metrics.json").read_text())["seeds"]
styles = {
    "Base": ("#333333", "X"), "Balanced": ("#13776d", "o"),
    "Positive only": ("#a45b0b", "^"), "Other task's adapter": ("#6655a4", "s"), "Joint": ("#377db0", "D"),
}
fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), sharex=True, sharey=True)
for ax, (task, title) in zip(axes, [("traffic", "Traffic lights in car scenes"), ("cup", "Cups in dining-table scenes")]):
    series = {}
    for key, report in tasks[task].items():
        before, after = key.split("__")
        if before != "baseline":
            continue
        series["Base"] = [report["holdout"]["baseline"]]
        label = "Balanced" if after.startswith("balanced") else (
            "Positive only" if after.startswith("positive_only") else "Other task's adapter")
        series.setdefault(label, []).append(report["holdout"]["candidate"])
    series["Joint"] = [r["tasks"][task]["baseline"]["holdout"]["candidate"] for r in joint.values()]
    for label, points in series.items():
        color, marker = styles[label]
        ax.scatter([100 * p["negative_images_with_false_alarms"] / p["negative_images"] for p in points],
                   [100 * p["recall"] for p in points], s=60, marker=marker,
                   facecolor=color, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_title(title)
    ax.set_xlabel("Negative images with a false alarm (%)")
    ax.grid(alpha=0.22)
    ax.set_xlim(-4, 104)
axes[0].set_ylabel("Box recall at IoU 0.5 (%)")
fig.legend([Line2D([], [], marker=m, color=c, linestyle="None") for c, m in styles.values()],
           list(styles), loc="lower center", frameon=False, ncols=5)
fig.tight_layout(rect=[0, 0.10, 1, 1])
fig.savefig(case / "recall_false_alarms.png", dpi=170)
