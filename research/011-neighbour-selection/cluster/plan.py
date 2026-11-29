"""Write the 011 graph list, RecBole configs, and ordered run list.

Usage: python plan.py <experiment-dir>

Outputs in <experiment-dir>: graphs.tsv, configs/<variant>.yaml, runs.tsv.
Run order: baselines, threshold-only, top-K only, top-K+threshold. Each
lambda=0.03 run directly follows its lambda=0.01 pair so both share the two
concurrent array slots.
"""

import sys
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parents[3] / "configs/recbole/bpr.yaml"
KS = (10, 20, 50)
THRESHOLDS = (0.6, 0.7, 0.8)
WEIGHTINGS = {"cosine": "cos", "uniform": "uni"}
LAMBDAS = {0.01: "l001", 0.03: "l003"}
L2 = 1e-4
MODELS = {
    "mf": ("ProfileBPR", {"l2": L2}),
    "lgcn": (
        "ProfileLightGCN",
        {"n_layers": 3, "require_pow": True, "reg_weight": 2 * L2},
    ),
}


def graphs():
    """(name, builder options) in queue order."""
    for weighting, short in WEIGHTINGS.items():
        for tau in THRESHOLDS:
            yield (
                "threshold",
                f"thr{round(tau * 100)}-{short}",
                (f"--selection threshold --threshold {tau} --weighting {weighting}"),
            )
    for weighting, short in WEIGHTINGS.items():
        for k in KS:
            yield (
                "topk",
                f"k{k}-{short}",
                f"--selection topk --k {k} --weighting {weighting}",
            )
    for weighting, short in WEIGHTINGS.items():
        for k in KS:
            for tau in THRESHOLDS:
                yield (
                    "topk_threshold",
                    f"k{k}-thr{round(tau * 100)}-{short}",
                    (
                        f"--selection topk_threshold --k {k} --threshold {tau} "
                        f"--weighting {weighting}"
                    ),
                )


def main(experiment_dir):
    root = Path(experiment_dir).resolve()
    configs = root / "configs"
    configs.mkdir(parents=True, exist_ok=False)
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    base["use_gpu"] = True
    base["seed"] = 0

    def write(variant, model, params):
        path = configs / f"{variant}.yaml"
        path.write_text(
            yaml.safe_dump({**base, "model": model, **params}, sort_keys=False),
            encoding="utf-8",
        )
        return f"{model}\t{variant}\t{path}"

    runs = [
        write(f"{prefix}-baseline", model, {**params, "similarity_weight": 0})
        for prefix, (model, params) in MODELS.items()
    ]
    graph_lines = []
    for _, name, options in graphs():
        graph = root / "graphs" / f"{name}.npz"
        graph_lines.append(f"{graph}\t{options}")
        for prefix, (model, params) in MODELS.items():
            for weight, short in LAMBDAS.items():
                runs.append(
                    write(
                        f"{prefix}-{name}-{short}",
                        model,
                        {
                            **params,
                            "similarity_weight": weight,
                            "profile_neighbours": str(graph),
                        },
                    )
                )
    (root / "graphs.tsv").write_text("\n".join(graph_lines) + "\n", encoding="utf-8")
    (root / "runs.tsv").write_text("\n".join(runs) + "\n", encoding="utf-8")
    print(f"{len(graph_lines)} graphs, {len(runs)} runs")


if __name__ == "__main__":
    main(sys.argv[1])
