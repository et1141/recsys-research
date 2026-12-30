"""95% user-bootstrap intervals for experiment 038.

Evaluates the best checkpoint of each run on VALID with the evaluation of the
pipeline, averages NDCG@10 over the seeds for each user, and resamples users in
pairs. Needs the checkpoints in $RECSYSUP_RUNS and writes intervals.csv here.

    python research/experiments/038-movies-mf-equal-length/intervals.py
"""

import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from recsysup.datasets import load_split
from recsysup.methods import METHODS, model_class
from recsysup.run import runs_root
from recsysup.spec import Spec, load_spec
from recsysup.training import engine
from recsysup.views import build_view

HERE = Path(__file__).parent
MF = ("mf", 0.0)
DRAWS = 10_000


class PerUser(engine.RunTrainer):
    """Keeps NDCG@10 of each user where the pipeline writes its export file."""

    def _export(self, interaction, scores, positive_u, positive_i):
        topk = torch.topk(scores, max(self.config["topk"]), dim=-1).indices
        positive = torch.zeros_like(scores, dtype=torch.int)
        positive[positive_u, positive_i] = 1
        hits = positive.gather(1, topk).cpu().numpy()
        counts = positive.sum(dim=1).cpu().numpy()
        values = engine.NDCG(self.config).metric_info(hits, counts)[:, 9]
        users = interaction[self.config["USER_ID_FIELD"]].tolist()
        self.values.update(zip(users, values.tolist(), strict=True))


def user_ndcg(spec: Spec) -> dict[tuple[str, float], np.ndarray]:
    """NDCG@10 per user, averaged over the seeds, for each (variant, weight)."""
    cells = spec.stage1_cells()
    method = METHODS[cells[0].method]
    stage = load_split(cells[0].dataset).stage(1)
    seeds: dict[tuple[str, float], list[np.ndarray]] = {}
    with (
        tempfile.TemporaryDirectory() as view_dir,
        tempfile.TemporaryDirectory() as tmp,
    ):
        engine.seed(0)
        native = build_view(
            stage,
            method.view,
            Path(view_dir),
            method.base,
            {**cells[0].params, "seed": 0},
        )
        native.config["checkpoint_dir"] = tmp
        model = model_class(method)(native.config, native.dataset)
        model = model.to(native.config["device"])
        for cell in cells:
            run_dir = runs_root() / cell.experiment / cell.run_key
            record = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
            # Our own checkpoint; RecBole pickles its Config.
            state = torch.load(
                run_dir / "model.pt", map_location="cpu", weights_only=False
            )
            model.load_state_dict(state["state_dict"])
            trainer = PerUser(native.config, model)
            trainer.native, trainer.export, trainer.values = native, True, {}
            trainer.evaluate(native.eval_loader, load_best_model=False)
            values = np.array([trainer.values[u] for u in sorted(trainer.values)])
            if abs(values.mean() - record["summary"]["valid/ndcg@10"]) > 1e-6:
                raise RuntimeError(f"{cell.run_key} does not reproduce its record")
            key = (cell.variant, float(cell.params["similarity_weight"]))
            seeds.setdefault(key, []).append(values)
    return {key: np.mean(values, axis=0) for key, values in seeds.items()}


def references(variant: str, weight: float) -> list[tuple[str, float]]:
    """MF, the shuffled control and MiniLM, the last two at the same weight."""
    found = [MF]
    if not variant.endswith("+shuffle"):
        found.append((f"{variant}+shuffle", weight))
        if "movies" in variant:
            found.append(("mf+minilm", weight))
    return found


def main() -> None:
    values = user_ndcg(load_spec(HERE / "spec.toml"))
    keys = list(values)
    table = np.stack([values[key] for key in keys])
    users = table.shape[1]
    rng = np.random.default_rng(0)
    means = np.concatenate(
        [
            rng.multinomial(users, np.full(users, 1 / users), size=500)
            @ table.T
            / users
            for _ in range(DRAWS // 500)
        ]
    )
    rows = []
    for i, key in enumerate(keys):
        for reference in references(*key) if key != MF else []:
            if reference not in values:
                continue
            j = keys.index(reference)
            change = table[i].mean() / table[j].mean() - 1
            low, high = np.percentile(means[:, i] / means[:, j] - 1, [2.5, 97.5])
            rows.append(
                [*key, reference[0], *(f"{x:.4f}" for x in (change, low, high))]
            )
    with (HERE / "intervals.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "weight", "reference", "change", "low", "high"])
        writer.writerows(rows)
    print(f"{users} users, {len(rows)} comparisons")


if __name__ == "__main__":
    main()
