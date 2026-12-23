"""Figure: share of preference answers supported by the review text, by model certainty."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INK, MUTED = "#191919", "#666666"
SERIES = (("accepted", "Accepted before (12 axes)", "#257de0"), ("new", "New, selected (15 axes)", "#f47230"))

d = pd.read_csv(HERE.parent / "artifacts/reading/verdicts.csv")
d["bin"] = pd.cut(d.known, [0.5, 0.65, 0.8, 1], labels=["0.50 to 0.65", "0.65 to 0.80", "above 0.80"])
fig, ax = plt.subplots(figsize=(7, 4), dpi=160)
for k, (group, label, color) in enumerate(SERIES):
    part = d[d.group == group].groupby("bin", observed=False).verdict
    share, n = part.apply(lambda v: (v == "supported").mean()) * 100, part.size()
    x = np.arange(len(share)) + (k - 0.5) * 0.36
    ax.bar(x, share, 0.34, color=color, label=label)
    for xi, s, m in zip(x, share, n, strict=True):
        ax.text(xi, s + 1.5, f"{s:.0f}%", ha="center", color=INK, fontsize=10)
        ax.text(xi, 2, f"n={m}", ha="center", color="white", fontsize=8)
ax.set_xticks(range(3), d.bin.cat.categories)
ax.set_xlabel("Model certainty that the review states a preference", color=MUTED)
ax.set_ylabel("Answers supported by the text (%)", color=MUTED)
ax.set_ylim(0, 100)
ax.set_title("Low-certainty preference answers are mostly unsupported", loc="left", color=INK, fontsize=12)
ax.grid(axis="y", color="#e4e4e4", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(length=0, colors=MUTED)
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(HERE / "support_by_certainty.png")
