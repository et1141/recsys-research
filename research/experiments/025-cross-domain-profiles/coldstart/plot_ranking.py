"""Figures of the EXP-025 cold-start ranking evaluation. Reads only artifacts/.

Usage: /opt/anaconda3/bin/python plot_ranking.py
Writes figures/ranking-{valid,test,natural}.png and figures/variants.png.
Bar = mean NDCG@10 over users; error bar = 95% percentile bootstrap CI over users
(10,000 resamples, seed 0) on the stored per-user arrays.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
FIG = HERE / "figures"

BLUE, ORANGE = "#257de0", "#f47230"
LIGHT_BLUE, DARK_BLUE = "#9cc5f2", "#1757a8"
LIGHT_ORANGE, DARK_ORANGE = "#f9b48f", "#c4501a"
POS = {"liked": ("≥4 stars", BLUE), "all": ("all ratings", ORANGE)}
ERR = {"lw": 1, "ecolor": "#555555"}
METHODS = [
    ("pop", "Popularity"),
    ("nn_random", "Random\nneighbours"),
    ("cf_books", "Books CF"),
    ("nn_genre", "Genre\nneighbours"),
    ("nn_pref", "JEV neighbours\n(pref)"),
    ("nn_prefwork", "JEV neighbours\n(prefwork)"),
    ("nn_all", "JEV neighbours\n(all features)"),
    ("ui_pref_rerank", "User–item\npref\n(rerank)"),
    ("ui_prefwork_rerank", "User–item\nprefwork\n(rerank)"),
    ("ui_item_rerank", "User–item\nitem profile\n(rerank)"),
]
plt.rcParams.update({
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#999999",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})


def mean_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


@cache
def load(split: str, pos: str):
    res = json.loads((ART / f"{split}-{pos}.json").read_text())
    per = pd.read_parquet(ART / f"{split}-{pos}-peruser.parquet")
    return res, per


@cache
def stat(split: str, pos: str, method: str) -> tuple[float, float, float]:
    _, per = load(split, pos)
    return mean_ci(per[f"ndcg:{method}"].to_numpy())


def bars(ax, x, mean, lo, hi, width, colour, label=None):
    ax.bar(x, mean, width, yerr=[[mean - lo], [hi - mean]], color=colour, capsize=2,
           error_kw=ERR, label=label)


def finish(ax, ticks, labels, ylabel, ymax, title, note=None):
    ax.set_xticks(ticks, labels)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper left", fontsize=12)
    ax.set_title(title, loc="left", fontsize=13, color="#444444", pad=28 if note else 14)
    if note:
        ax.text(0, 1.015, note, transform=ax.transAxes, fontsize=11, color="#777777",
                va="bottom")


def ranking_figure(split: str, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(18, 6))
    width = 0.38
    stats = {p: [stat(split, p, m) for m, _ in METHODS] for p in POS}
    ymax = max(h for p in POS for _, _, h in stats[p]) * 1.18
    for j, (pos, (name, colour)) in enumerate(POS.items()):
        base = stats[pos][0][0]
        for i, (mean, lo, hi) in enumerate(stats[pos]):
            x = i + (j - 0.5) * (width + 0.02)
            bars(ax, x, mean, lo, hi, width, colour, name if i == 0 else None)
            if i:
                ax.text(x, hi + ymax * 0.012, f"{(mean / base - 1) * 100:+.1f}%",
                        ha="center", fontsize=10.5, color="#333333")
    finish(ax, range(len(METHODS)), [lab for _, lab in METHODS], "NDCG@10", ymax, title,
           "Raw user–item scores (no rerank) are left out: their NDCG@10 is close to 0.")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def variants_figure(out: Path) -> None:
    groups = [("JEV neighbours VALID", "valid", "nn"), ("JEV neighbours TEST", "test", "nn"),
              ("User–item rerank VALID", "valid", "ui"), ("User–item rerank TEST", "test", "ui")]
    series = [("liked", "pref", "pref, ≥4 stars", LIGHT_BLUE),
              ("liked", "prefwork", "prefwork, ≥4 stars", DARK_BLUE),
              ("all", "pref", "pref, all ratings", LIGHT_ORANGE),
              ("all", "prefwork", "prefwork, all ratings", DARK_ORANGE)]

    def method(kind, var):
        return f"nn_{var}" if kind == "nn" else f"ui_{var}_rerank"

    vals = {(g, s): stat(split, pos, method(kind, var))
            for g, (_, split, kind) in enumerate(groups) for s, (pos, var, _, _) in enumerate(series)}
    ymax = max(v[2] for v in vals.values()) * 1.18
    fig, ax = plt.subplots(figsize=(14, 6))
    width = 0.2
    for g in range(len(groups)):
        for s, (_, var, label, colour) in enumerate(series):
            x = g + (s - 1.5) * (width + 0.01)
            mean, lo, hi = vals[(g, s)]
            bars(ax, x, mean, lo, hi, width, colour, label if g == 0 else None)
            if var == "prefwork":
                base = vals[(g, s - 1)][0]
                ax.text(x, hi + ymax * 0.012, f"{(mean / base - 1) * 100:+.1f}%",
                        ha="center", fontsize=10.5, color="#333333")
    finish(ax, range(len(groups)), [g[0] for g in groups], "NDCG@10", ymax,
           "Profile variants: preferences only (pref) vs preferences + work properties "
           "(prefwork); NDCG@10, 95% CI",
           "Δ above a prefwork bar: prefwork vs pref with the same positives.")
    ax.legend(frameon=False, loc="upper left", fontsize=12, ncol=4)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    notes = {"valid": "; optimistic: settings were selected on it",
             "test": "",
             "natural": "; chronological: ratings from 2012 on"}
    for split in ("valid", "test", "natural"):
        res_all, _ = load(split, "all")
        res_liked, _ = load(split, "liked")
        cohort = f"{res_all['cohort']:,} users"
        if res_liked["evaluated"] != res_all["cohort"]:
            cohort += f", {res_liked['evaluated']:,} with a ≥4-star target"
        if res_all["evaluated"] != res_all["cohort"]:
            cohort += f", {res_all['evaluated']:,} with any target"
        title = (f"{split.upper() if split != 'natural' else 'Natural cold readers'} "
                 f"({cohort}{notes[split]}): NDCG@10, mean with 95% bootstrap CI; "
                 "Δ vs popularity")
        ranking_figure(split, title, FIG / f"ranking-{split}.png")
    variants_figure(FIG / "variants.png")
    for old in FIG.glob("prefwork-vs-pref-*.png"):
        old.unlink()
    print("wrote", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
