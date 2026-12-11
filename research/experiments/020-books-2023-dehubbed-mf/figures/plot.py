"""Figures for experiment 020, read from W&B (group 020-books-2023-dehubbed-mf) or local exports.

    uv run --no-project --with wandb --with pandas --with matplotlib \
        python research/experiments/020-books-2023-dehubbed-mf/figures/plot.py \
        --local runs-all.json --paired paired-summary.json --audit hubness_audit.json [--wandb]

Writes hubness.png, lambda.png, valid.png, test.png, and paired.png beside this file.
--wandb also logs them as images to one run (job_type "figures") for the W&B report.
"""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = "adrian-walczak119-iiuwr/recsysup"
GROUP = "020-books-2023-dehubbed-mf"
OUT = Path(__file__).parent

COLOR = {
    "base": "#8c8c8c",
    "real": "#257de0",
    "shuffle": "#f47230",
}
LABEL = {
    "base": "Baseline (λ = 0)",
    "real": "+ Qwen3-0.6B profiles",
    "shuffle": "+ shuffled profiles",
}

INTERVENTIONS = [  # (short label, panel title, real variant, shuffle variant)
    (
        "Raw\ncosine",
        "Raw cosine",
        "mf+qwen3_06b",
        "mf+qwen3_06b+shuffle",
    ),
    (
        "ABTT3\n+ CSLS",
        "ABTT3 + CSLS",
        "mf+qwen3_06b-abtt3-csls",
        "mf+qwen3_06b-abtt3-csls+shuffle",
    ),
    (
        "ABTT3 + CSLS\n+ IDF",
        "ABTT3 + CSLS + IDF edge weights",
        "mf+qwen3_06b-abtt3-csls-idf",
        "mf+qwen3_06b-abtt3-csls-idf+shuffle",
    ),
    (
        "ABTT3 + CSLS\n+ InvDeg",
        "ABTT3 + CSLS + InvDeg (λ / deg(u))",
        "mf-invdeg+qwen3_06b-abtt3-csls",
        "mf-invdeg+qwen3_06b-abtt3-csls+shuffle",
    ),
]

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


def load_runs(local: Path | None = None) -> pd.DataFrame:
    if local is not None:
        raw = json.loads(local.read_text(encoding="utf-8"))
        iterable = raw.values() if isinstance(raw, dict) else raw
        rows = []
        for r in iterable:
            c = r["config"]
            s = r["summary"]
            rows.append(
                {
                    "stage": c["stage"],
                    "variant": c["variant"],
                    "lam": c["hparams.similarity_weight"],
                    "l2": c["hparams.l2"],
                    "cell": c["cell_id"],
                    "valid10": s.get("valid/ndcg@10"),
                    "test10": s.get("test/ndcg@10"),
                    "test20": s.get("test/ndcg@20"),
                }
            )
        return pd.DataFrame(rows)

    import wandb

    rows = []
    filters = {"group": GROUP, "jobType": "train"}
    for run in wandb.Api(timeout=120).runs(PROJECT, filters=filters):
        if run.summary.get("done") is not True:
            continue
        c = run.config
        rows.append(
            {
                "stage": c["stage"],
                "variant": c["variant"],
                "lam": c["hparams.similarity_weight"],
                "l2": c["hparams.l2"],
                "cell": c["cell_id"],
                "valid10": run.summary.get("valid/ndcg@10"),
                "test10": run.summary.get("test/ndcg@10"),
                "test20": run.summary.get("test/ndcg@20"),
            }
        )
    return pd.DataFrame(rows)


def plot_hubness(audit: dict) -> plt.Figure:
    """Zero-training hubness audit: MiniLM vs Qwen3-0.6B, Raw vs ABTT3+CSLS."""
    metrics = [
        ("mean_jaccard", "Co-interaction Jaccard", 1.0, ".4f", "higher = better"),
        ("top1pct_hub_share", "Top-1% hub share (%)", 100.0, ".1f", "lower = better"),
        ("mean_nbr_deg", "Mean neighbour degree", 1.0, ".1f", "dataset mean = 13.7"),
        ("zero_indeg_frac", "Zero in-degree users (%)", 100.0, ".1f", "lower = better"),
    ]
    encoders = [("MiniLM-L6-v2", "minilm"), ("Qwen3-0.6B", "qwen3_06b")]
    modes = [
        ("Raw cosine", "raw", "#f47230"),
        ("ABTT3 + CSLS", "abtt3+csls", "#257de0"),
    ]

    fig, axs = plt.subplots(2, 2, figsize=(10.2, 6.4))
    x = np.arange(len(encoders))
    width = 0.34

    for ax, (key, title, scale, fmt, subtitle) in zip(axs.flat, metrics, strict=True):
        vals_all = []
        for j, (label, suffix, color) in enumerate(modes):
            ys = [audit[f"{enc}/{suffix}"][key] * scale for _, enc in encoders]
            vals_all.extend(ys)
            pos = x + (j - 0.5) * (width + 0.04)
            bars = ax.bar(pos, ys, width, color=color, label=label)
            for bar, y in zip(bars, ys, strict=True):
                ax.annotate(
                    f"{y:{fmt}}",
                    (bar.get_x() + bar.get_width() / 2, y),
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    color="#222222",
                    xytext=(0, 3),
                    textcoords="offset points",
                )
        if key == "mean_jaccard":
            shuf = audit["qwen3_06b+shuffle"][key] * scale
            ax.axhline(shuf, color="#8c8c8c", ls="--", lw=1.3, label="Shuffled control")
        elif key == "mean_nbr_deg":
            ax.axhline(
                13.74, color="#8c8c8c", ls="--", lw=1.3, label="Dataset mean (13.7)"
            )
        ax.set_xticks(x, [e[0] for e in encoders])
        ax.set_ylim(0, max(vals_all) * 1.24)
        ax.set_title(
            f"{title} ({subtitle})", loc="left", fontsize=10.5, fontweight="bold"
        )
        ax.grid(axis="x", visible=False)

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "Zero-training graph audit on Books 2023 5-core (N = 14,562 users, k = 20, TRAIN split)",
        y=1.05,
        fontsize=11.5,
        color="#333333",
    )
    fig.tight_layout()
    return fig


def plot_lambda(runs: pd.DataFrame) -> plt.Figure:
    """Stage 1 VALID NDCG@10 vs penalty weight λ across the 4 interventions."""
    s1 = runs[runs.stage == 1]
    cells = (
        s1.groupby(["variant", "lam", "cell"])
        .valid10.agg(["mean", "std"])
        .reset_index()
    )
    base = cells[cells.variant == "mf"].sort_values("mean").iloc[-1]
    lo, hi = base["mean"] - base["std"], base["mean"] + base["std"]

    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.4), sharey=True)
    for ax, (_, title, v_real, v_shuf) in zip(axs.flat, INTERVENTIONS, strict=True):
        ax.axhline(base["mean"], color=COLOR["base"], ls="--", lw=1.5)
        ax.axhspan(lo, hi, color=COLOR["base"], alpha=0.14, lw=0)
        lams = sorted(cells[cells.variant == v_real].lam.unique())
        for var, role in [(v_real, "real"), (v_shuf, "shuffle")]:
            p = cells[cells.variant == var]
            best = p.loc[p.groupby("lam")["mean"].idxmax()].sort_values("lam")
            ax.errorbar(
                range(len(best)),
                best["mean"],
                yerr=best["std"],
                color=COLOR[role],
                lw=2,
                marker="o",
                ms=7,
                capsize=3,
                mec="white",
                mew=1.5,
                label=LABEL[role],
            )
        ax.set_xticks(range(len(lams)), [f"{x:g}" for x in lams])
        ax.set_xlim(-0.35, len(lams) - 0.65)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        ax.grid(axis="x", visible=False)

    for ax in axs[:, 0]:
        ax.set_ylabel("VALID NDCG@10")
    for ax in axs[1]:
        ax.set_xlabel("penalty weight λ")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=COLOR["base"], ls="--", lw=1.5))
    labels.append(LABEL["base"])
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "Stage 1 (Books 2023 5-core, MF): VALID NDCG@10 vs λ "
        "(best l2 per point; mean ± std, 3 seeds)",
        y=1.05,
        fontsize=11,
        color="#333333",
    )
    fig.tight_layout()
    return fig


def _draw_bar_panel(
    ax: plt.Axes,
    stats: pd.DataFrame,
    ylabel: str,
    panel_title: str,
    show_legend: bool = True,
) -> None:
    base_m = stats.loc["mf", "mean"]
    width = 0.25
    ymax = float((stats["mean"] + stats["std"]).max()) * 1.18
    ymin = max(0.0, float((stats["mean"] - stats["std"]).min()) * 0.72)

    for i, (_short, _, v_real, v_shuf) in enumerate(INTERVENTIONS):
        variants = [("mf", "base"), (v_real, "real"), (v_shuf, "shuffle")]
        for j, (var, role) in enumerate(variants):
            x = i + (j - 1) * (width + 0.02)
            y, err = stats.loc[var, "mean"], stats.loc[var, "std"]
            ax.bar(
                x,
                y,
                width,
                yerr=err,
                color=COLOR[role],
                capsize=2.5,
                error_kw={"lw": 1, "ecolor": "#444444"},
                label=LABEL[role] if i == 0 else None,
            )
            if j > 0:
                ax.text(
                    x,
                    y + err + (ymax - ymin) * 0.022,
                    f"{(y / base_m - 1) * 100:+.1f}%",
                    ha="center",
                    fontsize=8.5,
                    color="#222222",
                )
    ax.axhline(base_m, color=COLOR["base"], ls=":", lw=1.0, alpha=0.8)
    ax.set_xticks(range(len(INTERVENTIONS)), [g[0] for g in INTERVENTIONS])
    ax.set_ylabel(ylabel)
    ax.set_ylim(ymin, ymax)
    ax.grid(axis="x", visible=False)
    ax.set_title(panel_title, loc="left", fontsize=10.5, fontweight="bold")
    if show_legend:
        ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)


def plot_valid(runs: pd.DataFrame) -> plt.Figure:
    selection = json.loads((OUT.parent / "selection.json").read_text(encoding="utf-8"))
    cells = {v["cell_id"] for v in selection["variants"].values()}
    s1 = runs[(runs.stage == 1) & runs.cell.isin(cells)]
    stats = s1.groupby("variant").valid10.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    _draw_bar_panel(
        ax,
        stats,
        "VALID NDCG@10",
        "Stage 1 (Books 2023 5-core, MF): VALID NDCG@10 of selected cells "
        "(mean ± std, 3 seeds; Δ vs baseline; optimistic)",
        show_legend=True,
    )
    fig.tight_layout()
    return fig


def plot_test(runs: pd.DataFrame) -> plt.Figure:
    s2 = runs[runs.stage == 2]
    stats10 = s2.groupby("variant").test10.agg(["mean", "std"])
    stats20 = s2.groupby("variant").test20.agg(["mean", "std"])

    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.6))
    _draw_bar_panel(axs[0], stats10, "TEST NDCG@10", "TEST NDCG@10", show_legend=False)
    _draw_bar_panel(axs[1], stats20, "TEST NDCG@20", "TEST NDCG@20", show_legend=False)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "Stage 2 (Books 2023 5-core, MF): TEST performance on refit TRAIN+VALID "
        "(mean ± std, 3 confirm seeds; Δ vs baseline)",
        y=1.06,
        fontsize=11,
        color="#333333",
    )
    fig.tight_layout()
    return fig


def plot_paired(paired: dict) -> plt.Figure:
    """Forest plot of paired per-user TEST Δ NDCG@10 (95% CI) overall and by history length."""
    strata = [
        ("Overall\n(N=14,562)", paired["overall"]),
        ("Short ≤5\n(n=5,299)", paired["by_history_len"]["len_short(<=5)"]),
        ("Mid 6–10\n(n=4,483)", paired["by_history_len"]["len_mid(6-10)"]),
        ("Long >10\n(n=4,780)", paired["by_history_len"]["len_long(>10)"]),
    ]
    colors = {
        "Raw cosine": "#8c8c8c",
        "ABTT3 + CSLS": "#257de0",
        "ABTT3 + CSLS + IDF": "#16a34a",
        "ABTT3 + CSLS + InvDeg": "#7c3aed",
    }
    series = [
        ("Raw cosine", "mf+qwen3_06b", "mf+qwen3_06b+shuffle"),
        ("ABTT3 + CSLS", "mf+qwen3_06b-abtt3-csls", "mf+qwen3_06b-abtt3-csls+shuffle"),
        (
            "ABTT3 + CSLS + IDF",
            "mf+qwen3_06b-abtt3-csls-idf",
            "mf+qwen3_06b-abtt3-csls-idf+shuffle",
        ),
        (
            "ABTT3 + CSLS + InvDeg",
            "mf-invdeg+qwen3_06b-abtt3-csls",
            "mf-invdeg+qwen3_06b-abtt3-csls+shuffle",
        ),
    ]

    fig, axs = plt.subplots(1, 2, figsize=(11.8, 5.2), sharey=True)
    y_base = np.arange(len(strata)) * 1.25
    offsets = np.linspace(-0.32, 0.32, len(series))

    panels = [
        (axs[0], "Real vs +shuffle (semantic signal)", lambda r, s: f"{r} vs {s}"),
        (axs[1], "Real vs MF baseline (net gain)", lambda r, s: f"{r} vs mf"),
    ]
    for ax, title, key_fn in panels:
        ax.axvline(0.0, color="#333333", lw=1.2, ls="--")
        for off, (label, v_real, v_shuf) in zip(offsets, series, strict=True):
            key = key_fn(v_real, v_shuf)
            means = [d[key]["mean_diff"] * 1e3 for _, d in strata]
            cis = [1.96 * d[key]["se"] * 1e3 for _, d in strata]
            ax.errorbar(
                means,
                y_base + off,
                xerr=cis,
                fmt="o",
                color=colors[label],
                lw=2,
                ms=6,
                capsize=3,
                label=label,
            )
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Mean paired Δ NDCG@10 (× 10⁻³, 95% CI)")
        ax.grid(axis="y", visible=False)

    axs[0].set_yticks(y_base, [s[0] for s in strata])
    axs[0].invert_yaxis()

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "Paired per-user TEST Δ NDCG@10 across history-length strata "
        "(averaged over 3 confirm seeds; error bars = ±1.96 SE)",
        y=1.05,
        fontsize=11,
        color="#333333",
    )
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, help="exported runs-all.json")
    parser.add_argument("--paired", type=Path, help="exported paired-summary.json")
    parser.add_argument("--audit", type=Path, help="exported hubness_audit.json")
    parser.add_argument("--wandb", action="store_true", help="log the figures to W&B")
    args = parser.parse_args()

    runs = load_runs(args.local)
    paths: dict[str, Path] = {}
    for name, fn in [
        ("lambda", plot_lambda),
        ("valid", plot_valid),
        ("test", plot_test),
    ]:
        paths[name] = OUT / f"{name}.png"
        fig = fn(runs)
        fig.savefig(paths[name], dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(paths[name])

    if args.paired is not None:
        paired = json.loads(args.paired.read_text(encoding="utf-8"))
        paths["paired"] = OUT / "paired.png"
        fig = plot_paired(paired)
        fig.savefig(paths["paired"], dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(paths["paired"])

    if args.audit is not None:
        audit = json.loads(args.audit.read_text(encoding="utf-8"))
        paths["hubness"] = OUT / "hubness.png"
        fig = plot_hubness(audit)
        fig.savefig(paths["hubness"], dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(paths["hubness"])

    if args.wandb:
        import wandb

        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        entity, project = PROJECT.split("/")
        with wandb.init(
            entity=entity,
            project=project,
            group=GROUP,
            job_type="figures",
            id=f"{GROUP}-figures",
            resume="allow",
            name=f"{GROUP}-figures",
            config={"experiment": GROUP, "git_commit": commit},
        ) as run:
            run.log({f"figures/{k}": wandb.Image(str(p)) for k, p in paths.items()})
            print(run.url)


if __name__ == "__main__":
    main()
