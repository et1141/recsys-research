"""Figures for the profile sanity check. Reads only artifacts/consistency.json.

Usage:
    python plot_consistency.py [--input artifacts/consistency.json] [--outdir figures]

Writes consistency.png (per dimension) and consistency-genre.png (per genre).
Bar = Pearson r across users between the user's Books profile and Movies profile;
error bar = the 95% CI stored in the JSON (only for "same user" and "other reviewers").
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
ERR = {"lw": 1, "ecolor": "#555555"}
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
SERIES = [("same", "same user", BLUE), ("style", "same user, style removed", ORANGE),
          ("other", "films described by other reviewers", GREEN)]


def label(dim: str) -> str:
    if dim == "log_chars":
        return "review\nlength"
    for prefix in ("preference_", "work_"):
        if dim.startswith(prefix):
            dim = dim[len(prefix):]
    words = dim.replace("_", " ").split()
    if len(words) >= 2:
        k = (len(words) + 1) // 2
        return " ".join(words[:k]) + "\n" + " ".join(words[k:])
    return words[0]


def values(r):
    """Per series: (r, lo, hi) or None when absent."""
    out = {"same": (r["r"], *r["ci"])}
    rs = r["style_controlled"]["r"]
    out["style"] = None if rs is None else (rs, None, None)
    ow = r.get("other_writers")
    out["other"] = None if not ow else (ow["r"], *ow["ci"])
    return out


def draw(ax, names, vals, series, width):
    used = set()
    k = len(series)
    for i, v in enumerate(vals):
        for s, (key, lab, colour) in enumerate(series):
            if v.get(key) is None:
                continue
            x = i + (s - (k - 1) / 2) * (width + 0.01)
            r, lo, hi = v[key]
            yerr = None if lo is None else [[r - lo], [hi - r]]
            ax.bar(x, r, width, yerr=yerr, color=colour, capsize=2, error_kw=ERR,
                   label=None if key in used else lab)
            used.add(key)
    ax.set_xticks(range(len(names)), names)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Pearson r")


def dims_figure(data, out):
    rows = data["dimensions"]
    top = [r for r in rows if r["group"] == "preferences"]
    bottom = [r for r in rows if r["group"] in ("work properties", "author", "style")]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(18, 11))
    ymax = max(max(r["r"], r["ci"][1]) for r in rows) * 1.12
    draw(a1, [label(r["dimension"]) for r in top], [values(r) for r in top], SERIES[:2], 0.38)
    names = [label(r["dimension"]) for r in bottom]
    draw(a2, names, [values(r) for r in bottom], SERIES, 0.27)
    for ax, sub in ((a1, "Preferences"), (a2, "Work properties, author style and review length")):
        ax.set_ylim(0, ymax)
        ax.set_title(sub, loc="left", fontsize=13, fontweight="bold", pad=8)
        ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=12)
    n = data["meta"]["n_users_both"]
    nulls = max(max(abs(r["null"][0]), abs(r["null"][1])) for r in rows)
    fig.suptitle(f"Do a user's Books and Movies profiles agree? Pearson r across {n:,} TRAIN "
                 f"users (random user pairs: |r| < {nulls:.2f})", x=0.01, ha="left",
                 fontsize=14, color="#444444")
    fig.text(0.01, -0.005,
             "Error bars: 95% bootstrap CI. Style removed: each domain residualized on the "
             "user's mean log review length, author expertise and engagement (no CI stored).\n"
             "Other reviewers: the Movies side is the mean profile of the user's films written "
             "by independent film reviewers.", fontsize=11, color="#777777", ha="left",
             va="top")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def genre_figure(data, out):
    genre, others = data["genre"], data.get("genre_other_writers")
    rows = sorted(genre["per_genre"], key=lambda r: r["r"], reverse=True)
    other = {r["genre"]: r for r in others["per_genre"]} if others else {}
    vals = [{"same": (r["r"], *r["ci"]),
             "other": (other[r["genre"]]["r"], *other[r["genre"]]["ci"])
             if r["genre"] in other else None} for r in rows]
    fig, ax = plt.subplots(figsize=(18, 6.5))
    draw(ax, [label(r["genre"]).replace(" ", "\n") for r in rows], vals,
         [SERIES[0], SERIES[2]], 0.38)
    ymax = max(v[k][2] for v in vals for k in v if v[k]) * 1.15
    ax.set_ylim(0, ymax)
    ax.set_ylabel("Pearson r, genre share")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=12)
    cos = genre["cosine"]
    oc = f", other reviewers {others['cosine']['same_user']:.2f}" if others else ""
    ax.set_title(f"Genre share per genre, Books vs Movies (95% CI). 15-genre mix cosine: "
                 f"same user {cos['same_user']:.2f}{oc}, random pairs "
                 f"{cos['random_pairs_mean']:.2f}", loc="left", fontsize=13,
                 color="#444444", pad=14)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, default=HERE / "artifacts" / "consistency.json")
    ap.add_argument("--outdir", type=Path, default=HERE / "figures")
    args = ap.parse_args()
    data = json.loads(args.input.read_text())
    args.outdir.mkdir(parents=True, exist_ok=True)
    dims_figure(data, args.outdir / "consistency.png")
    if data.get("genre"):
        genre_figure(data, args.outdir / "consistency-genre.png")
    print(f"wrote {args.outdir}/consistency*.png")


if __name__ == "__main__":
    main()
