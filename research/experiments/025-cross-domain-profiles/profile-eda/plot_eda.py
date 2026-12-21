"""Figures of the JEV feature analysis; reads only artifacts/eda.json.

/opt/anaconda3/bin/python plot_eda.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#b4b4b4"
TEXT = "#555555"
AXES = {
    "pace": ("pace", "slow", "fast"),
    "complexity": ("complexity", "simple", "complex"),
    "intensity": ("intensity", "calm", "intense"),
    "originality": ("originality", "usual", "unusual"),
    "tonal_levity": ("tone", "grim", "light"),
    "character_vs_plot": ("focus", "plot", "character"),
    "sexual_sensuality": ("sensuality", "chaste", "erotic"),
    "character_warmth": ("warmth", "abrasive", "warm"),
}
TICKS = [f"{n}\n{lo} →\n{hi}" for n, lo, hi in AXES.values()]
GENRES = {
    "children_family": "children, family",
    "comedy": "comedy",
    "romance": "romance",
    "drama_literary": "drama, literary",
    "historical_fiction": "historical fiction",
    "mystery_crime_thriller": "mystery, thriller",
    "horror_supernatural": "horror",
    "action_adventure_war": "action, adventure",
    "science_fiction_fantasy": "sci-fi, fantasy",
    "biography_true_story": "biography",
    "nonfiction_informational": "nonfiction",
    "religion_spirituality": "religion",
    "instructional_fitness_howto": "how-to, fitness",
    "music_performance": "music",
    "other": "other",
}
plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#999999",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def save(fig, name, title, subtitle, top):
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.text(
        0.012,
        1 - 0.12 / h,
        title,
        fontsize=19,
        color="#444444",
        va="top",
        weight="bold",
    )
    fig.text(
        0.012,
        1 - 0.52 / h,
        subtitle,
        fontsize=13,
        color="#777777",
        va="top",
        linespacing=1.4,
    )
    fig.savefig(OUT / name, dpi=130, facecolor="white")
    plt.close(fig)


def bars(ax, series, ticks, fmt=None):
    """series: (label, colour, values, error intervals or None)."""
    width = 0.8 / len(series)
    for i, (label, colour, values, err) in enumerate(series):
        x = np.arange(len(values)) + (i - (len(series) - 1) / 2) * width
        y = np.array(values)
        yerr = None if err is None else np.abs(np.array(err).T - y)
        kw = {"ecolor": "#444444", "capsize": 3, "error_kw": {"lw": 1.2}}
        ax.bar(x, y, width * 0.94, color=colour, label=label, yerr=yerr, **kw)
        if fmt:
            for a, b in zip(x, y, strict=True):
                ax.text(a, b, fmt(b), ha="center", va="bottom", fontsize=12, color=TEXT)
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_xlim(-0.55, len(ticks) - 0.45)


def coverage(d):
    s = d["summary"]
    share = lambda q, dom: 100 * s[q][dom]["stated_share"]
    name = lambda q: (
        "genre"
        if q.endswith("genre")
        else AXES[q.replace("sensation_", "").split("_", 1)[1]][0]
    )
    groups = [
        ("What the work is like", [q for q in s if q.startswith("work_")]),
        ("What the reviewer likes", [q for q in s if q.startswith("preference_")]),
    ]
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.4), sharey=True)
    for ax, (title, qs) in zip(axs, groups, strict=True):
        qs = sorted(qs, key=lambda q: -share(q, "books") - share(q, "movies"))
        bars(
            ax,
            [
                ("Books", BLUE, [share(q, "books") for q in qs], None),
                ("Movies", ORANGE, [share(q, "movies") for q in qs], None),
            ],
            [name(q) for q in qs],
            lambda v: f"{v:.0f}",
        )
        ax.tick_params(axis="x", labelrotation=30)
        plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
        ax.set_title(title, loc="left", fontsize=15, color=TEXT)
    axs[0].set_ylabel("% of reviews with a clear answer")
    axs[0].set_ylim(0, 108)
    axs[1].legend(frameon=False, loc="upper right", ncol=2)
    save(
        fig,
        "coverage.png",
        "How often does a review say anything about each feature?",
        "Share of reviews where the LLM is more than 50% sure that the text answers the question.",
        0.87,
    )


def work_vs_reader(d):
    fig, axs = plt.subplots(2, 2, figsize=(16, 9), sharey=True, sharex=True)
    kinds = {
        "work": "“What the work is like” answers",
        "preference": "“What I like” answers",
    }
    for i, dom in enumerate(("books", "movies")):
        for j, (kind, title) in enumerate(kinds.items()):
            r = d["work_vs_reader"][dom][kind]
            bars(
                axs[i, j],
                [
                    (
                        "same work, different reviewers",
                        BLUE,
                        [r[a]["item"]["icc"] for a in AXES],
                        None,
                    ),
                    (
                        "same reviewer, different works",
                        ORANGE,
                        [r[a]["user"]["icc"] for a in AXES],
                        None,
                    ),
                ],
                TICKS,
                lambda v: f"{v:.2f}",
            )
            axs[i, j].set_title(
                f"{dom.capitalize()}: {title}", loc="left", fontsize=15, color=TEXT
            )
    for ax in axs[:, 0]:
        ax.set_ylabel("agreement (ICC)")
    for ax in axs[1]:
        ax.tick_params(axis="x", labelsize=12)
    axs[0, 0].set_ylim(0, 0.98)
    axs[0, 0].legend(frameon=False, loc="upper left", ncol=2, fontsize=12)
    save(
        fig,
        "work-vs-reader.png",
        "Do the answers follow the work or the reader?",
        "Agreement between reviews: 0 = no more alike than random reviews, 1 = identical. "
        "If “what I like” described the reader, its orange bars would be high.\n"
        "Reviewer agreement is measured after removing what other people say about the same work.",
        0.885,
    )


def genre_profile(d):
    g = d["genre_profile"]
    rows = [k for k in GENRES if any(k in g[dom]["genres"] for dom in g)]
    fig, axs = plt.subplots(1, 2, figsize=(16, 9.6), sharey=True)
    for ax, dom in zip(axs, ("books", "movies"), strict=True):
        m = np.full((len(rows), len(AXES)), np.nan)
        for i, k in enumerate(rows):
            cell = g[dom]["genres"].get(k)
            for j, a in enumerate(AXES):
                if cell and cell["stated"][a] >= 100:
                    m[i, j] = cell["mean"][a]
        ax.imshow(m, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
        for (i, j), v in np.ndenumerate(m):
            text = (
                "–"
                if np.isnan(v)
                else f"{v:+.1f}".replace("-", "−")
                .replace("+0.0", "0")
                .replace("−0.0", "0")
            )
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=13,
                color="white" if abs(v) > 0.5 else "#333333",
            )
        ax.set_xticks(range(len(AXES)), TICKS, fontsize=12)
        ax.set_yticks(range(len(rows)), [GENRES[k] for k in rows])
        ax.set_title(dom.capitalize(), loc="left", fontsize=15, color=TEXT)
        ax.grid(False)
        ax.spines[:].set_visible(False)
    save(
        fig,
        "genre-profile.png",
        "Do the features make sense for known genres?",
        "Average answer per genre. Red (+) = close to the second word under the column, "
        "blue (−) = close to the first word, white = 0, the middle of the scale.\n"
        "Genre is also read from the review by the LLM. “–” = fewer than 100 answers "
        "or fewer than 300 reviews.",
        0.895,
    )


def match_same(d):
    m = d["match_same_review"]
    fig, ax = plt.subplots(figsize=(16, 6.4))
    series = [
        ("work matches the stated taste", BLUE, "same"),
        ("work conflicts with the stated taste", ORANGE, "opposite"),
    ]
    bars(
        ax,
        [
            (lab, c, [m[a][k]["rating"] for a in AXES], [m[a][k]["ci"] for a in AXES])
            for lab, c, k in series
        ],
        TICKS,
    )
    for i, a in enumerate(AXES):
        for dx, k in ((-0.2, "same"), (0.2, "opposite")):
            ax.text(
                i + dx,
                1.06,
                f"n={m[a][k]['n'] / 1000:.0f}k",
                ha="center",
                fontsize=12,
                color="white",
            )
            v = m[a][k]
            ax.text(
                i + dx,
                v["ci"][1] + 0.05,
                f"{v['rating']:.1f}",
                ha="center",
                fontsize=13,
                color=TEXT,
            )
    ax.set_ylim(1, 5.6)
    ax.set_yticks(range(1, 6))
    ax.set_ylabel("mean star rating")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    save(
        fig,
        "match-rating-same-review.png",
        "Do people rate a work lower when it conflicts with the taste they state?",
        "Reviews with a clear answer to both questions; Books and Movies together; 95% intervals. "
        "Taste, work and rating come from the SAME review:\n"
        "this shows that the answers fit the text, not that they can predict a rating.",
        0.84,
    )


def match_independent(d):
    m = {a: d["match_independent"][a]["stated_preference"] for a in AXES}
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.8))
    q = lambda k, f: [m[a]["quartiles"][k][f] for a in AXES]
    bars(
        axs[0],
        [
            ("best match (top 25%)", BLUE, q("top", "residual"), q("top", "ci")),
            (
                "worst match (bottom 25%)",
                ORANGE,
                q("bottom", "residual"),
                q("bottom", "ci"),
            ),
        ],
        TICKS,
    )
    axs[0].set_title(
        "Rating compared with other reviewers of the film (stars)",
        loc="left",
        fontsize=15,
        color=TEXT,
    )
    bars(
        axs[1],
        [
            (
                "real preferences",
                GREEN,
                [m[a]["slope"] for a in AXES],
                [m[a]["ci"] for a in AXES],
            ),
            (
                "preferences shuffled between users",
                GREY,
                [m[a]["null"]["mean"] for a in AXES],
                [m[a]["null"]["range"] for a in AXES],
            ),
        ],
        TICKS,
    )
    axs[1].set_title(
        "Extra stars for one step (1 SD × 1 SD) of better match",
        loc="left",
        fontsize=15,
        color=TEXT,
    )
    axs[0].set_ylim(-0.21, 0.15)
    axs[1].set_ylim(-0.03, 0.12)
    for ax in axs:
        ax.axhline(0, color="#777777", lw=1)
        ax.legend(frameon=False, loc="upper left", ncol=2)
        ax.tick_params(axis="x", labelsize=12)
    save(
        fig,
        "match-rating-independent.png",
        "Does a taste stated in BOOK reviews predict how the same person rates FILMS?",
        "No shared text: taste comes from the user's book reviews, film features come from "
        "other people's reviews. 95% intervals.\n"
        "Scale: the largest gap here is about 0.1 star. In the same-review figure the gaps are about 2 stars.",
        0.85,
    )


def reviews_needed(d):
    r = d["reviews_needed"]
    x = np.arange(len(r["sizes"]))
    fig, axs = plt.subplots(1, 2, figsize=(16, 6.8), sharey=True)
    kinds = {
        "preference": "“What I like” features",
        "work": "“What the work is like” features",
    }
    palette = [
        BLUE,
        ORANGE,
        GREEN,
        "#8e5bd0",
        "#d63384",
        "#8a6d3b",
        "#e0a800",
        "#666666",
    ]
    for ax, (kind, title) in zip(axs, kinds.items(), strict=True):
        ends = {}
        for c, a in zip(palette, AXES, strict=True):
            ax.plot(x, r[kind][a], color=c, lw=2.2, marker="o", ms=6, mec="white")
            ends[a] = (r[kind][a][-1], c)
        order = sorted(ends, key=lambda a: ends[a][0])
        pos = np.array([ends[a][0] for a in order])
        for _ in range(200):  # push labels apart, evenly up and down
            for k in range(len(pos) - 1):
                push = max(0, 0.047 - (pos[k + 1] - pos[k])) / 2
                pos[k], pos[k + 1] = pos[k] - push, pos[k + 1] + push
        for a, label_y in zip(order, pos, strict=True):
            y, c = ends[a]
            ax.plot([x[-1] + 0.06, x[-1] + 0.2], [y, label_y], color=c, lw=1)
            ax.text(
                x[-1] + 0.24, label_y, f"{AXES[a][0]} {y:.2f}", color=c, va="center"
            )
        ax.set_xticks(x, r["sizes"])
        ax.set_xlim(-0.15, len(x) + 0.15)
        ax.set_xlabel("number of book reviews in each profile")
        ax.set_title(title, loc="left", fontsize=15, color=TEXT)
    axs[0].set_ylim(0, 1.05)
    axs[0].set_ylabel("correlation of two profiles of one user")
    save(
        fig,
        "reviews-needed.png",
        "How many reviews do we need for a stable user profile?",
        f"Two profiles of the same user are made from different reviews and compared "
        f"(1 = same order of users, 0 = noise).\n{r['users']:,} users with at least 40 book reviews; "
        "average of 20 random draws.",
        0.86,
    )


def main():
    d = json.loads((HERE / "artifacts" / "eda.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    for draw in (
        coverage,
        work_vs_reader,
        genre_profile,
        match_same,
        match_independent,
        reviews_needed,
    ):
        draw(d)


if __name__ == "__main__":
    main()
