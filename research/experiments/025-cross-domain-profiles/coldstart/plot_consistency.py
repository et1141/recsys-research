"""Figure for the profile sanity check. Reads only artifacts/consistency.json.

Usage:
    python plot_consistency.py [--input artifacts/consistency.json] [--output figures/consistency.png]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
R_COLOR, STYLE_COLOR, CEIL_COLOR, NULL_COLOR = "#257de0", "#f47230", "#191919", "#d9d9d9"
OTHERS_COLOR = "#00b894"

GROUP_TITLES = {"preferences": "Preferences", "work properties": "Work properties",
                "author": "Author", "style": "Style reference"}


def label(dim: str) -> str:
    for prefix in ("preference_", "work_"):
        if dim.startswith(prefix):
            dim = dim[len(prefix):]
    if dim == "log_chars":
        return "log(review length)"
    return dim.replace("author_", "").replace("_", " ")


def nan(x):
    return float("nan") if x is None else x


def panel_dimensions(ax, rows):
    groups = list(dict.fromkeys(r["group"] for r in rows))
    y, ticks, labels, headers = 0.0, [], [], []
    pos = {}
    for g in groups:
        headers.append((y, GROUP_TITLES.get(g, g)))
        y += 1.0
        for r in (r for r in rows if r["group"] == g):
            pos[r["dimension"]] = y
            ticks.append(y)
            labels.append(label(r["dimension"]))
            y += 1.0
        y += 0.4

    for r in rows:
        yy = pos[r["dimension"]]
        lo, hi = r["null"]
        ax.fill_betweenx([yy - 0.38, yy + 0.38], lo, hi, color=NULL_COLOR, lw=0, zorder=1)
        ax.plot(r["ci"], [yy, yy], color=R_COLOR, lw=2, solid_capstyle="round", zorder=3)
        ax.plot(r["r"], yy, "o", ms=7, color=R_COLOR, mec="white", mew=1.5, zorder=4)
        rs = nan(r["style_controlled"]["r"])
        ax.plot(rs, yy, "D", ms=6.5, mfc="none", mec=STYLE_COLOR, mew=1.8, zorder=5)
        ax.plot(nan(r["ceiling"]), yy, "|", ms=13, mew=2, color=CEIL_COLOR, zorder=2)
        if r.get("other_writers"):
            ax.plot(r["other_writers"]["r"], yy, "^", ms=8, color=OTHERS_COLOR, mec="white",
                    mew=1, zorder=5)

    for yy, title in headers:
        ax.text(0.0, yy, title, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=10.5, fontweight="bold", color=TEXT)
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.4, -0.8)
    ax.axvline(0, color=TEXT2, lw=0.8, zorder=0)
    ax.set_xlabel("Pearson r across users, Books mean vs Movies mean", color=TEXT)
    ax.set_title("Cross-domain consistency per dimension", loc="left", color=TEXT, fontsize=12)
    handles = [
        Line2D([], [], color=R_COLOR, marker="o", mec="white", lw=2, ms=7,
               label="same user: r, 95% CI"),
        Line2D([], [], ls="none", marker="D", mfc="none", mec=STYLE_COLOR, mew=1.8, ms=6.5,
               label="same user, style removed"),
        Line2D([], [], ls="none", marker="^", color=OTHERS_COLOR, mec="white", ms=8,
               label="Movies side from other reviewers of the same films"),
        Line2D([], [], ls="none", marker="|", color=CEIL_COLOR, mew=2, ms=13,
               label="split-half ceiling"),
        Patch(color=NULL_COLOR, label="random user pairs (95% range)"),
    ]
    return handles


def panel_genre(ax, genre, others=None):
    rows = sorted(genre["per_genre"], key=lambda r: r["r"])
    other = {r["genre"]: r for r in others["per_genre"]} if others else {}
    for i, r in enumerate(rows):
        lo, hi = r["null"]
        ax.fill_betweenx([i - 0.38, i + 0.38], lo, hi, color=NULL_COLOR, lw=0, zorder=1)
        yo = i - 0.15 if other else i
        ax.plot(r["ci"], [yo, yo], color=R_COLOR, lw=2, solid_capstyle="round", zorder=3)
        ax.plot(r["r"], yo, "o", ms=7, color=R_COLOR, mec="white", mew=1.5, zorder=4)
        if r["genre"] in other:
            o = other[r["genre"]]
            ax.plot(o["ci"], [i + 0.15] * 2, color=OTHERS_COLOR, lw=2, solid_capstyle="round",
                    zorder=3)
            ax.plot(o["r"], i + 0.15, "^", ms=8, color=OTHERS_COLOR, mec="white", mew=1,
                    zorder=4)
    ax.set_yticks(range(len(rows)), [r["genre"].replace("_", " ") for r in rows])
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.axvline(0, color=TEXT2, lw=0.8, zorder=0)
    ax.set_xlabel("Pearson r, genre share in Books vs Movies", color=TEXT)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlim(left=min(0.0, ax.get_xlim()[0]) - 0.02)
    cos = genre["cosine"]
    sub = (f"15-genre mix cosine: same user {cos['same_user']:.2f}"
           + (f" (other reviewers {others['cosine']['same_user']:.2f})" if others else "")
           + f", random pairs {cos['random_pairs_mean']:.2f}")
    ax.set_title("Genre share per genre", loc="left", color=TEXT, fontsize=12, pad=22)
    ax.text(0, 1.01, sub, transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5,
            color=TEXT2)


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelcolor=TEXT, length=0, labelsize=9.5)
    ax.tick_params(axis="x", length=3)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=HERE / "artifacts" / "consistency.json")
    ap.add_argument("--output", type=Path, default=HERE / "figures" / "consistency.png")
    args = ap.parse_args()
    data = json.loads(args.input.read_text())

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 9), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.32})
    handles = panel_dimensions(ax1, data["dimensions"])
    if data.get("genre"):
        panel_genre(ax2, data["genre"], data.get("genre_other_writers"))
    for ax in (ax1, ax2):
        style(ax)
    n = data["meta"]["n_users_both"]
    fig.suptitle(f"Do Books and Movies JEV profiles of the same TRAIN user agree? "
                 f"(n = {n:,} users with both domains)", x=0.01, ha="left", color=TEXT,
                 fontsize=13)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.96), ncol=3,
               frameon=False, fontsize=9.5, handletextpad=0.5, columnspacing=2.0)
    fig.text(0.01, 0.005,
             "Ceiling: sqrt of the Spearman-Brown-corrected within-Books and within-Movies "
             "split-half r (users with >= 2 reviews). Style removed: each domain residualized "
             "on its user mean log length, author expertise and engagement.\n"
             "Other reviewers: the user's own Movies text is replaced by the mean profile of "
             "the same films from independent film reviewers (work properties and genre only).",
             fontsize=8.5, color=TEXT2, ha="left", va="bottom")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
