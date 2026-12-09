"""Figures for experiment 016, read from the result CSVs beside the ticket.

    uv run --no-project --with matplotlib \
        python research/experiments/016-feature-ablation/figures/plot.py

Writes test.png (stage 2, TEST NDCG@10 per variant) and lambda.png (stage 1, VALID
NDCG@10 against the penalty weight λ, best learning-rate/l2 cell per point).
"""

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
EXP = HERE.parent
GRAY, BLUE, ORANGE, AQUA, VIOLET = "#8c8c8c", "#257de0", "#f47230", "#00b894", "#6a4ce2"
KIND = {  # variant -> (label, color)
    "mf": ("MF (no profile)", GRAY),
    "mf+minilm": ("+ MiniLM text (reference)", VIOLET),
    "mf+n30": ("+ 30 NOUL features", BLUE),
    "mf+f18": ("+ 18 score/choice features", BLUE),
    "mf+n30+shuffle": ("+ 30 NOUL, shuffled", ORANGE),
    "mf+f18+shuffle": ("+ 18 features, shuffled", ORANGE),
    "mf+f18-values": ("+ values (5)", AQUA),
    "mf+f18-style": ("+ review style (4)", AQUA),
    "mf+f18-demo": ("+ demographics, lifestyle (8)", AQUA),
    "mf+f18-expertise": ("+ technical expertise (1)", AQUA),
}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999999",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    }
)


def read(name: str) -> list[dict]:
    with (EXP / name).open() as f:
        return list(csv.DictReader(f))


def test_figure() -> None:
    by = defaultdict(list)
    for r in read("results-stage2.csv"):
        by[r["variant"]].append(float(r["test/ndcg@10"]))
    base = st.mean(by["mf"])
    order = sorted(by, key=lambda v: st.mean(by[v]))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for y, v in enumerate(order):
        label, color = KIND[v]
        m, s = st.mean(by[v]), st.stdev(by[v])
        ax.barh(y, m, height=0.62, color=color, edgecolor="white", linewidth=2)
        ax.errorbar(m, y, xerr=s, color="#333333", capsize=3, linewidth=1)
        ax.scatter(by[v], [y] * len(by[v]), s=10, color="#333333", zorder=3)
        if v != "mf":
            ax.text(m + s + 0.0002, y, f"{100 * (m / base - 1):+.1f}%", va="center",
                    fontsize=9, color="#444444")
    ax.axvline(base, color=GRAY, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(order)), [KIND[v][0] for v in order])
    ax.set_xlim(0.024, 0.0335)
    ax.set_xlabel("TEST NDCG@10 (mean ± std, 3 seeds; dots = seeds)")
    ax.set_title("016 · MF on Instruments: profile penalty, stage 2", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(HERE / "test.png", dpi=160)


def lambda_figure() -> None:
    cells = defaultdict(list)
    for r in read("results-stage1.csv"):
        cells[(r["variant"], float(r["similarity_weight"]), r["cell_id"])].append(
            float(r["valid/ndcg@10"])
        )
    best = {}
    for (v, lam, _), xs in cells.items():
        if st.mean(xs) > best.get((v, lam), (-1, 0))[0]:
            best[(v, lam)] = (st.mean(xs), st.stdev(xs))
    base = best[("mf", 0.0)][0]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    shown = ["mf+minilm", "mf+n30", "mf+f18", "mf+n30+shuffle", "mf+f18+shuffle"]
    styles = {"mf+f18": "--", "mf+f18+shuffle": "--"}
    for v in shown:
        lams = sorted(lam for (w, lam) in best if w == v)
        ms = [best[(v, lam)][0] for lam in lams]
        ss = [best[(v, lam)][1] for lam in lams]
        label, color = KIND[v]
        ax.errorbar(lams, ms, yerr=ss, color=color, linestyle=styles.get(v, "-"),
                    linewidth=2, marker="o", markersize=5, capsize=3, label=label)
    ax.axhline(base, color=GRAY, linestyle=":", linewidth=1.2, label=KIND["mf"][0])
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 1], ["0.01", "0.1", "1"])
    ax.set_xlabel("penalty weight λ")
    ax.set_ylabel("VALID NDCG@10 (best lr/l2 cell)")
    ax.set_title("016 · stage 1: VALID NDCG@10 against λ", loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "lambda.png", dpi=160)


if __name__ == "__main__":
    test_figure()
    lambda_figure()
