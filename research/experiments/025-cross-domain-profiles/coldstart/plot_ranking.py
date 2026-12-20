"""Figures of the EXP-025 cold-start ranking evaluation. Reads only artifacts/.

Usage: /opt/anaconda3/bin/python plot_ranking.py
Writes figures/ranking-{valid,test,natural}.png and figures/prefwork-vs-pref-{valid,test}.png.
The 95% CI of a method's mean NDCG@10 is a percentile bootstrap over users
(10,000 resamples, seed 0) on the stored per-user arrays.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
FIG = HERE / "figures"

POS = {"liked": ("≥4 stars", "#257de0"), "all": ("all ratings", "#f47230")}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
REFS = {"pop": "pop", "cf_books": "Books CF", "nn_random": "random nn"}
REF_STYLE = {"pop": ":", "cf_books": "--", "nn_random": "-."}
ROWS = [  # (method, label); None = group gap
    ("nn_pref", "nn  pref"), ("nn_prefwork", "nn  prefwork"), ("nn_work", "nn  work"),
    ("nn_genre", "nn  genre"), ("nn_all", "nn  all"), None,
    ("ui_pref_raw", "ui  pref  (raw)"), ("ui_prefwork_raw", "ui  prefwork  (raw)"),
    ("ui_item_raw", "ui  item  (raw)"), None,
    ("ui_pref_rerank", "ui  pref  (rerank)"), ("ui_prefwork_rerank", "ui  prefwork  (rerank)"),
    ("ui_item_rerank", "ui  item  (rerank)"), None,
    ("cf_books", "Books CF"), ("nn_random", "random nn"), ("pop", "popularity"),
]
PAIR_LABELS = {"nn_prefwork - nn_pref": "nn: prefwork − pref",
               "ui_prefwork_raw - ui_pref_raw": "ui raw: prefwork − pref",
               "ui_prefwork_rerank - ui_pref_rerank": "ui rerank: prefwork − pref"}


def mean_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def load(split: str, pos: str):
    res = json.loads((ART / f"{split}-{pos}.json").read_text())
    per = pd.read_parquet(ART / f"{split}-{pos}-peruser.parquet")
    return res, per


def style(ax) -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def ranking_figure(split: str, title: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.2), sharey=True)
    ypos, labels, y = [], [], 0.0
    for r in ROWS:
        if r is None:
            y += 0.6
            continue
        ypos.append(y)
        labels.append(r[1])
        y += 1
    xmax = 0.0
    for ax, pos in zip(axes, ("liked", "all")):
        res, per = load(split, pos)
        name, colour = POS[pos]
        for b, ls in REF_STYLE.items():
            v = res["methods"][b]["ndcg"]
            ax.axvline(v, color=MUTED, linestyle=ls, linewidth=1, zorder=1)
        rows = [r for r in ROWS if r is not None]
        for yy, (m, _) in zip(ypos, rows):
            mean, lo, hi = mean_ci(per[f"ndcg:{m}"].to_numpy())
            xmax = max(xmax, hi)
            ref = m in REFS
            c = MUTED if ref else colour
            ax.plot([lo, hi], [yy, yy], color=c, linewidth=2, solid_capstyle="round", zorder=2)
            ax.plot(mean, yy, "o", color=c, markersize=8, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=3)
            sh = res["methods"][m].get("shuffle")
            if sh is not None:
                ax.plot(sh["shuffled"], yy, "o", markersize=7, markerfacecolor="none",
                        markeredgecolor=MUTED, alpha=0.6, zorder=2)
        ax.set_title(f"positives: {name}\n{res['evaluated']:,} of {res['cohort']:,} users with ≥1 target",
                     color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("NDCG@10 (mean over users, 95% bootstrap CI)", color=TEXT)
        style(ax)
    for ax in axes:
        ax.set_xlim(-0.02 * xmax, xmax * 1.08)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(labels, fontsize=10)
    axes[0].invert_yaxis()
    # Legend: reference lines and shuffled marker.
    handles = [plt.Line2D([], [], color=MUTED, linestyle=ls, linewidth=1, label=f"{REFS[b]} (mean)")
               for b, ls in REF_STYLE.items()]
    handles.append(plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
                              markeredgecolor=MUTED, alpha=0.6, markersize=7,
                              label="shuffled users (expected NDCG@10)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5,
               labelcolor=TEXT, bbox_to_anchor=(0.55, 0.0))
    fig.suptitle(title, color=TEXT, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def pair_figure(split: str, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    keys = list(PAIR_LABELS)
    for j, pos in enumerate(("liked", "all")):
        res, _ = load(split, pos)
        name, colour = POS[pos]
        for i, k in enumerate(keys):
            p = res["pairs"][k]
            yy = i + (j - 0.5) * 0.28
            ax.plot([p["lo"], p["hi"]], [yy, yy], color=colour, linewidth=2,
                    solid_capstyle="round")
            ax.plot(p["diff"], yy, "o", color=colour, markersize=8, markeredgecolor="white",
                    markeredgewidth=1.5, label=f"{name} (n = {res['evaluated']:,})" if i == 0 else None)
            ax.annotate(f"{p['diff']:+.4f}", (p["hi"], yy), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([PAIR_LABELS[k] for k in keys], fontsize=10)
    ax.invert_yaxis()
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + (hi - lo) * 0.15)
    ax.set_xlabel("paired difference in NDCG@10 (95% bootstrap CI over users)", color=TEXT)
    style(ax)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    fig.legend(frameon=False, fontsize=9.5, loc="lower center", ncol=2, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    names = {"valid": "VALID", "test": "TEST", "natural": "natural cold readers"}
    for split in ("valid", "test", "natural"):
        cohort = json.loads((ART / f"{split}-all.json").read_text())["cohort"]
        target = "chronological, movie ratings from 2012 on" if split == "natural" else "hidden movie ratings of any year"
        ranking_figure(split, f"EXP-025 {names[split]} ({cohort:,} users): NDCG@10 "
                       f"from Books profiles; targets = {target}", FIG / f"ranking-{split}.png")
        if split != "natural":
            pair_figure(split, f"EXP-025 {names[split]} ({cohort:,} users): prefwork − pref, NDCG@10",
                        FIG / f"prefwork-vs-pref-{split}.png")
    print("wrote", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
