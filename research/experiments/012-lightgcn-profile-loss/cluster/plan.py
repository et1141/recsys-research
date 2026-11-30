"""Generate the fixed eleven-run validation screen; never submit jobs."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

VARIANTS = (
    ("mean-final", "mean", "final"),
    ("mean-initial", "mean", "initial"),
    ("pairwise-l2-final", "pairwise_l2", "final"),
    ("pairwise-l2-initial", "pairwise_l2", "initial"),
    ("pairwise-cosine-final", "pairwise_cosine", "final"),
)
LAMBDAS = ((0.001, "l0001"), (0.01, "l001"))
BASE = Path(__file__).resolve().parents[4] / "configs/recbole/bpr.yaml"


def main(experiment_dir, graph):
    root = Path(experiment_dir).resolve()
    graph = Path(graph).resolve()
    if not graph.is_file():
        raise FileNotFoundError(graph)
    configs = root / "configs"
    configs.mkdir(parents=True, exist_ok=False)
    base = yaml.safe_load(BASE.read_text(encoding="utf-8"))
    base.update(
        model="ProfileLightGCN",
        use_gpu=True,
        seed=0,
        n_layers=3,
        require_pow=True,
        reg_weight=0.0002,
        evaluate_test=False,
    )
    rows = []

    def write(name, loss, level, weight):
        params = {
            **base,
            "similarity_weight": weight,
            "profile_loss_type": loss,
            "profile_embedding_level": level,
        }
        if weight:
            params["profile_neighbours"] = str(graph)
        path = configs / f"{name}.yaml"
        path.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
        rows.append(f"ProfileLightGCN\t{name}\t{path}")

    write("lgcn-baseline", "mean", "final", 0)
    for name, loss, level in VARIANTS:
        for weight, suffix in LAMBDAS:
            write(f"lgcn-{name}-{suffix}", loss, level, weight)
    (root / "runs.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "plan.json").write_text(
        json.dumps(
            {
                "runs": len(rows),
                "seed": 0,
                "lambdas": [x[0] for x in LAMBDAS],
                "evaluate_test": False,
                "graph": str(graph),
                "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
                "selection_metric": "valid/ndcg@10",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} validation-only configurations to {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment_dir", type=Path)
    parser.add_argument("--graph", required=True, type=Path)
    args = parser.parse_args()
    main(args.experiment_dir, args.graph)
