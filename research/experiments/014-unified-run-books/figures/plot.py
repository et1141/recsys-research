"""Figures for experiment 014, read from W&B (group 014-unified-run-books) or --local JSON.

    uv run --no-project --with wandb --with pandas --with matplotlib \
        python research/experiments/014-unified-run-books/figures/plot.py [--local FILE] [--wandb]

Writes lambda.png, valid.png and test.png beside this file. --wandb also logs them as
images to one run (job_type "figures") for the W&B report.
"""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = "adrian-walczak119-iiuwr/recsysup"
GROUP = "014-unified-run-books"
OUT = Path(__file__).parent
COLOR = {"none": "#8c8c8c", "minilm": "#257de0", "minilm+shuffle": "#f47230"}
LABEL = {
    "none": "Baseline",
    "minilm": "+ MiniLM profiles",
    "minilm+shuffle": "+ shuffled profiles",
}
AXES = [
    "hparams.learning_rate",
    "hparams.l2",
    "hparams.reg_weight",
    "hparams.hidden_dropout_prob",
    "hparams.dropout_prob",
]
PANELS = [  # (method, neighbour mode, title)
    ("mf", None, "MF"),
    ("lightgcn", None, "LightGCN"),
    ("sasrec", "query", "SASRec · query"),
    ("sasrec", "query-mean", "SASRec · query-mean"),
    ("gru4rec", "query", "GRU4Rec · query"),
    ("gru4rec", "query-mean", "GRU4Rec · query-mean"),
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
        rows = [
            {
                "stage": r["stage"],
                "method": r["method"],
                "variant": r["variant"],
                "profile": r["profile"],
                "mode": r.get("mode"),
                "lam": r["lam"],
                "cell": r["cell"],
                **{k: r.get(k) for k in AXES},
                "valid": r.get("valid/ndcg@10"),
                "test": r.get("test/ndcg@10"),
            }
            for r in raw
        ]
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
                "method": c["method"],
                "variant": c["variant"],
                "profile": c["profile"],
                "mode": c.get("hparams.neighbour_mode"),
                "lam": c["hparams.similarity_weight"],
                "cell": c["cell_id"],
                **{k: c.get(k) for k in AXES},
                "valid": run.summary.get("valid/ndcg@10"),
                "test": run.summary.get("test/ndcg@10"),
            }
        )
    return pd.DataFrame(rows)


def plot_lambda(runs: pd.DataFrame) -> plt.Figure:
    s1 = runs[runs.stage == 1]
    keys = ["method", "profile", "mode", "lam", "cell"]
    cells = s1.groupby(keys, dropna=False).valid.agg(["mean", "std"]).reset_index()
    fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.2), sharey=True)
    for ax, (method, mode, title) in zip(axs.flat, PANELS, strict=True):
        c = cells[cells.method == method]
        base = c[c.profile == "none"].sort_values("mean").iloc[-1]
        lo, hi = base["mean"] - base["std"], base["mean"] + base["std"]
        ax.axhline(base["mean"], color=COLOR["none"], ls="--", lw=1.5)
        ax.axhspan(lo, hi, color=COLOR["none"], alpha=0.12, lw=0)
        lams = sorted(c[c.profile != "none"].lam.unique())
        for profile in ["minilm", "minilm+shuffle"]:
            p = c[c.profile == profile]
            if mode:
                p = p[p["mode"] == mode]
            best = p.loc[p.groupby("lam")["mean"].idxmax()].sort_values("lam")
            ax.errorbar(
                range(len(best)),
                best["mean"],
                yerr=best["std"],
                color=COLOR[profile],
                lw=2,
                marker="o",
                ms=7,
                capsize=3,
                mec="white",
                mew=1.5,
                label=LABEL[profile],
            )
        ax.set_xticks(range(len(lams)), [f"{x:g}" for x in lams])
        ax.set_xlim(-0.4, len(lams) - 0.6)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="x", visible=False)
    for ax in axs[:, 0]:
        ax.set_ylabel("VALID NDCG@10")
    for ax in axs[1]:
        ax.set_xlabel("penalty weight λ")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=COLOR["none"], ls="--", lw=1.5))
    labels.append("Baseline (λ = 0)")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "Stage 1 (Amazon Books 10-core): effect of the profile penalty "
        "(best other hyper-parameters per point; mean ± std, 3 seeds)",
        y=1.05,
        fontsize=11,
        color="#444444",
    )
    fig.tight_layout()
    return fig


def plot_bars(stats: pd.DataFrame, ylabel: str, title: str) -> plt.Figure:
    """Baseline / +MiniLM / +shuffle per method; stats: mean, std per variant."""
    groups = [  # (label, baseline, +minilm, +shuffle)
        ("MF", "mf", "mf+minilm", "mf+minilm+shuffle"),
        ("LightGCN", "lightgcn", "lightgcn+minilm", "lightgcn+minilm+shuffle"),
    ]
    for method, name in [("sasrec", "SASRec"), ("gru4rec", "GRU4Rec")]:
        for mode in ["query", "query-mean"]:
            v = f"{method}-{mode}+minilm"
            groups.append((f"{name}\n{mode}", method, v, f"{v}+shuffle"))
    ymax = float((stats["mean"] + stats["std"]).max()) * 1.22
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    width = 0.26
    for i, (_, *variants) in enumerate(groups):
        base = stats.loc[variants[0], "mean"]
        for j, (variant, profile) in enumerate(zip(variants, COLOR, strict=True)):
            x = i + (j - 1) * (width + 0.02)
            y, err = stats.loc[variant]
            ax.bar(
                x,
                y,
                width,
                yerr=err,
                color=COLOR[profile],
                capsize=2,
                error_kw={"lw": 1, "ecolor": "#555555"},
                label=LABEL[profile] if i == 0 else None,
            )
            if j:
                ax.text(
                    x,
                    y + err + ymax * 0.016,
                    f"{(y / base - 1) * 100:+.1f}%",
                    ha="center",
                    fontsize=8,
                    color="#333333",
                )
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, ymax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_title(
        title,
        loc="left",
        fontsize=11,
        color="#444444",
        pad=22,
    )
    fig.tight_layout()
    return fig


def plot_valid(runs: pd.DataFrame) -> plt.Figure:
    selection = json.loads((OUT.parent / "selection.json").read_text(encoding="utf-8"))
    cells = {v["cell_id"] for v in selection["variants"].values()}
    s1 = runs[(runs.stage == 1) & runs.cell.isin(cells)]
    return plot_bars(
        s1.groupby("variant").valid.agg(["mean", "std"]),
        "VALID NDCG@10",
        "Stage 1 (Amazon Books): VALID NDCG@10 of the selected cells (mean ± std, 3 seeds; "
        "Δ vs baseline; optimistic: cells were selected on it)",
    )


def plot_test(runs: pd.DataFrame) -> plt.Figure:
    return plot_bars(
        runs[runs.stage == 2].groupby("variant").test.agg(["mean", "std"]),
        "TEST NDCG@10",
        "Stage 2 (Amazon Books): TEST NDCG@10 "
        "(refit on TRAIN+VALID; mean ± std, 3 seeds; Δ vs baseline)",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, help="read exported runs-all.json instead of W&B")
    parser.add_argument("--wandb", action="store_true", help="log the figures to W&B")
    args = parser.parse_args()
    runs = load_runs(args.local)
    paths = {}
    plots = [("lambda", plot_lambda), ("valid", plot_valid), ("test", plot_test)]
    for name, plot in plots:
        paths[name] = OUT / f"{name}.png"
        plot(runs).savefig(paths[name], dpi=160, bbox_inches="tight")
        print(paths[name])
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
            id=f"{GROUP}-figures",  # one run per experiment; reruns update it
            resume="allow",
            name=f"{GROUP}-figures",
            config={"experiment": GROUP, "git_commit": commit},
        ) as run:
            run.log({f"figures/{k}": wandb.Image(str(p)) for k, p in paths.items()})
            print(run.url)


if __name__ == "__main__":
    main()
