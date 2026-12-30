"""Table and figure for experiment 038, read from W&B.

    uv run --no-project --with wandb --with pandas --with matplotlib \
        python research/experiments/038-movies-mf-equal-length/figures/plot.py

Writes results.csv (one row per run) beside the ticket and valid.png beside this file.
"""

from pathlib import Path

import matplotlib
import pandas as pd
import wandb

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = "adrian-walczak119-iiuwr/recsysup"
GROUP = "038-movies-mf-equal-length"
OUT = Path(__file__).parent
METRICS = ["ndcg@10", "recall@10", "mrr@10", "gauc"]
PROFILES = {
    "minilm": "MiniLM",
    "minilm+shuffle": "MiniLM\nshuffled",
    "movies_all36": "JEV\nall 36",
    "movies_all36+shuffle": "JEV all 36\nshuffled",
    "movies_core12": "JEV\ncore 12",
    "movies_core12_addon": "JEV core 12\n+ add-on",
    "movies_keep4": "JEV\nkeep 4",
}
WEIGHTS = {0.001: "#84b9f3", 0.003: "#257de0", 0.01: "#0f4a96"}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c2c2c2",
        "axes.grid": True,
        "grid.color": "#e7e7e7",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    }
)


def load_runs() -> pd.DataFrame:
    filters = {"group": GROUP, "jobType": "train"}
    rows = []
    for run in wandb.Api(timeout=60).runs(PROJECT, filters=filters, per_page=100):
        if run.summary.get("done") is not True or "invalid" in run.tags:
            continue
        rows.append(
            {
                "profile": run.config["profile"],
                "weight": run.config["hparams.similarity_weight"],
                "seed": run.config["seed"],
                **{m: run.summary.get(f"valid/{m}") for m in METRICS},
                "best_epoch": run.summary["best_epoch"],
                "epochs": run.summary["epochs_completed"],
                "device": run.config["device"],
                "run_key": run.config["run_key"],
            }
        )
    return pd.DataFrame(rows).sort_values(["profile", "weight", "seed"])


def plot_valid(runs: pd.DataFrame) -> plt.Figure:
    stats = runs.groupby(["profile", "weight"])["ndcg@10"].agg(["mean", "std"])
    base, base_std = stats.loc[("none", 0.0)]
    ymax = float((stats["mean"] + stats["std"]).max()) * 1.25
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    width = 0.2
    for i, profile in enumerate(PROFILES):
        bars = [(base, base_std, "#8c8c8c", "MF, no profile")]
        bars += [
            (*stats.loc[(profile, weight)], color, f"weight {weight:g}")
            for weight, color in WEIGHTS.items()
        ]
        for j, (mean, std, color, label) in enumerate(bars):
            x = i + (j - 1.5) * (width + 0.02)
            ax.bar(
                x,
                mean,
                width,
                yerr=std,
                color=color,
                capsize=2,
                error_kw={"lw": 1, "ecolor": "#555555"},
                label=label if i == 0 else None,
            )
            if j:
                ax.text(
                    x,
                    mean + std + ymax * 0.015,
                    f"{(mean / base - 1) * 100:+.1f}".replace("-", "−"),
                    ha="center",
                    fontsize=8,
                    color="#333333",
                )
    ax.set_xticks(range(len(PROFILES)), PROFILES.values())
    ax.set_ylabel("VALID NDCG@10")
    ax.set_ylim(0, ymax)
    ax.grid(axis="x", visible=False)
    ax.legend(
        facecolor="white", edgecolor="none", framealpha=1, ncol=4, loc="upper left"
    )
    ax.set_title(
        "Movies 2014 (train before 2012, valid 2012): MF with a profile penalty, "
        "100 epochs in every run\n(best VALID epoch; mean ± std, 3 seeds; "
        "the numbers show the change vs MF in %)",
        loc="left",
        fontsize=11,
        color="#444444",
        pad=12,
    )
    fig.tight_layout()
    return fig


def main() -> None:
    runs = load_runs()
    runs.to_csv(OUT.parent / "results.csv", index=False)
    plot_valid(runs).savefig(OUT / "valid.png", dpi=160, bbox_inches="tight")
    print(f"{len(runs)} runs")


if __name__ == "__main__":
    main()
