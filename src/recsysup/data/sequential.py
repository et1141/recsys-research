"""Coarse-time chronological Amazon histories for experiment 007."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from recsysup.data.amazon_magazine import (
    Review,
    latest_per_pair,
    load_reviews,
    normalize_text,
    sha256,
    write_inter,
)

PROTOCOL = "amazon-instruments-sequential-recbole-v2"


@dataclass
class SequentialBenchmark:
    user_tokens: np.ndarray
    item_tokens: np.ndarray
    train: dict[int, list[int]]
    valid: dict[int, int]
    test: dict[int, int]
    manifest: dict
    manifest_sha256: str


def chronological_rows(rows: list[Review]) -> tuple[list[Review], dict]:
    """Discard ambiguous repetitions before core filtering; never reintroduce rows."""
    unique = latest_per_pair(rows)
    text_seen: set[tuple[str, str]] = set()
    text_filtered = []
    for row in unique:
        text = normalize_text(row.text)
        if text and (row.user, text) in text_seen:
            continue
        if text:
            text_seen.add((row.user, text))
        text_filtered.append(row)
    ordered = text_filtered
    before_core = len(ordered)
    while True:
        users = Counter(row.user for row in ordered)
        kept = [row for row in ordered if users[row.user] >= 5]
        items = Counter(row.item for row in kept)
        kept = [row for row in kept if items[row.item] >= 5]
        if len(kept) == len(ordered):
            break
        ordered = kept
    if not kept:
        raise ValueError("chronological filtering produced no 5-core")
    return kept, {
        "raw_rows": len(rows),
        "unique_pairs": len(unique),
        "unique_user_text_rows": len(text_filtered),
        "rows_before_core": before_core,
        "retained_rows": len(kept),
    }


def prepare_sequential(raw: Path, directory: Path) -> SequentialBenchmark:
    """Create immutable split files or validate an existing prepared version."""
    source_sha = sha256(raw)
    recipe_sha = sha256(Path(__file__))
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest["source_sha256"] != source_sha
            or manifest["recipe_sha256"] != recipe_sha
            or manifest["protocol_id"] != PROTOCOL
        ):
            raise ValueError("prepared sequential data identity differs")
        for name, digest in manifest["outputs"].items():
            if Path(name).name != name or sha256(directory / name) != digest:
                raise ValueError("prepared sequential split checksum mismatch")
        splits = {}
        import csv

        for name in ("train", "valid", "test"):
            with (directory / f"{name}.inter").open(encoding="utf-8") as handle:
                splits[name] = [
                    Review(
                        r["user_id:token"],
                        r["item_id:token"],
                        int(r["timestamp:float"]),
                        "",
                    )
                    for r in csv.DictReader(handle, delimiter="\t")
                ]
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("refuse to overwrite incomplete sequential dataset")
        retained, counts = chronological_rows(load_reviews(raw))
        by_user: dict[str, list[Review]] = defaultdict(list)
        for row in retained:
            by_user[row.user].append(row)
        splits = {name: [] for name in ("train", "valid", "test")}
        for rows in by_user.values():
            if len(rows) < 5 or any(a.time > b.time for a, b in pairwise(rows)):
                raise ValueError(
                    "histories must have nondecreasing times and at least five items"
                )
            splits["train"].extend(rows[:-2])
            splits["valid"].append(rows[-2])
            splits["test"].append(rows[-1])
        directory.mkdir(parents=True, exist_ok=True)
        for name, rows in splits.items():
            write_inter(directory / f"{name}.inter", rows)
        manifest = {
            "protocol_id": PROTOCOL,
            "source_sha256": source_sha,
            "recipe_sha256": recipe_sha,
            "counts": counts,
            "users": len(by_user),
            "items": len({row.item for row in retained}),
            "split_counts": {name: len(rows) for name, rows in splits.items()},
            "outputs": {
                f"{name}.inter": sha256(directory / f"{name}.inter") for name in splits
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    users = ["[PAD]", *sorted({r.user for r in splits["train"]})]
    items = ["[PAD]", *sorted({r.item for rows in splits.values() for r in rows})]
    user_map, item_map = (
        {t: i for i, t in enumerate(users)},
        {t: i for i, t in enumerate(items)},
    )
    train: dict[int, list[int]] = defaultdict(list)
    for row in splits["train"]:
        train[user_map[row.user]].append(item_map[row.item])
    valid = {user_map[r.user]: item_map[r.item] for r in splits["valid"]}
    test = {user_map[r.user]: item_map[r.item] for r in splits["test"]}
    if set(train) != set(valid) or set(train) != set(test):
        raise ValueError("held-out users differ from training cohort")
    return SequentialBenchmark(
        np.asarray(users),
        np.asarray(items),
        dict(train),
        valid,
        test,
        manifest,
        sha256(manifest_path),
    )


def load_recbole_sequential(benchmark, directory: Path, settings):
    """Export fixed chronological prefixes and let RecBole load and sample them.

    All train prefixes are used, with right padding supplied by RecBole. Full
    train-history exclusion uses RecBole Sampler rather than RepeatableSampler.
    Validation sees train history; test additionally sees the validation item.
    """
    from types import SimpleNamespace

    import torch

    from recsysup.recbole_compat import apply_numpy2_compat

    apply_numpy2_compat()
    from recbole.config import Config
    from recbole.data.dataloader import FullSortEvalDataLoader, TrainDataLoader
    from recbole.data.dataset import SequentialDataset
    from recbole.data.interaction import Interaction
    from recbole.sampler import Sampler

    directory.mkdir(parents=True, exist_ok=True)
    name = directory.name
    header = "user_id:token\titem_id:token\titem_id_list:token_seq\n"
    for split in ("train", "valid", "test"):
        with (directory / f"{name}.{split}.inter").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            stream.write(header)
            for user in sorted(benchmark.train):
                history = list(benchmark.train[user])
                if len(history) < 2:
                    raise ValueError("each training history needs at least two items")
                if (
                    benchmark.valid[user] in history
                    or benchmark.test[user] in history
                    or benchmark.test[user] == benchmark.valid[user]
                ):
                    raise ValueError("held-out labels overlap evaluation history")
                if split == "train":
                    examples = [
                        (history[:j], history[j]) for j in range(1, len(history))
                    ]
                elif split == "valid":
                    examples = [(history, benchmark.valid[user])]
                else:
                    examples = [
                        (history + [benchmark.valid[user]], benchmark.test[user])
                    ]
                for context, target in examples:
                    tokens = " ".join(
                        str(benchmark.item_tokens[i])
                        for i in context[-settings.max_length :]
                    )
                    stream.write(
                        f"{benchmark.user_tokens[user]}\t{benchmark.item_tokens[target]}\t{tokens}\n"
                    )
    config = Config(
        model="SASRec",
        dataset=name,
        config_dict={
            "data_path": str(directory.resolve().parent),
            "benchmark_filename": ["train", "valid", "test"],
            "load_col": {"inter": ["user_id", "item_id", "item_id_list"]},
            "alias_of_item_id": ["item_id_list"],
            "filter_inter_by_user_or_item": False,
            "user_inter_num_interval": "[0,inf)",
            "item_inter_num_interval": "[0,inf)",
            "MAX_ITEM_LIST_LENGTH": settings.max_length,
            "n_layers": settings.n_blocks,
            "n_heads": settings.n_heads,
            "hidden_size": settings.embedding_size,
            "inner_size": settings.embedding_size * 4,
            "hidden_dropout_prob": settings.dropout,
            "attn_dropout_prob": settings.dropout,
            "loss_type": "BPR",
            "similarity_weight": settings.similarity_weight,
            "seed": settings.seed,
            "reproducibility": True,
            "use_gpu": settings.device.startswith("cuda"),
            "gpu_id": (
                settings.device.split(":")[-1] if ":" in settings.device else "0"
            )
            if settings.device.startswith("cuda")
            else "",
            "learning_rate": settings.learning_rate,
            "epochs": settings.epochs,
            "stopping_step": settings.patience,
            "train_batch_size": settings.batch_size,
            "eval_batch_size": settings.eval_batch_size,
            "worker": 0,
            "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1},
            "eval_args": {"mode": "full", "order": "TO", "group_by": "user"},
            "metrics": ["NDCG", "Recall", "Hit", "MRR"],
            "topk": [5, 10, 20],
            "valid_metric": "NDCG@10",
            "metric_decimal_place": 12,
            "save_dataset": False,
            "save_dataloaders": False,
            "show_progress": False,
            "log_wandb": False,
        },
    )
    dataset = SequentialDataset(config)
    train, valid, test = dataset.build()
    user_tokens = dataset.field2id_token["user_id"]
    item_tokens = dataset.field2id_token["item_id"]
    users = {str(token): i for i, token in enumerate(user_tokens)}
    items = {str(token): i for i, token in enumerate(item_tokens)}
    mapped_train, mapped_valid, mapped_test = {}, {}, {}
    for old_user, history in benchmark.train.items():
        user = users[str(benchmark.user_tokens[old_user])]
        mapped_train[user] = [items[str(benchmark.item_tokens[i])] for i in history]
        mapped_valid[user] = {
            items[str(benchmark.item_tokens[benchmark.valid[old_user]])]
        }
        mapped_test[user] = {
            items[str(benchmark.item_tokens[benchmark.test[old_user]])]
        }
    # Include first items, which occur only as context and are absent from train targets.
    pairs = [(u, i) for u, history in mapped_train.items() for i in history]
    history_dataset = train.copy(
        Interaction(
            {
                "user_id": torch.tensor([u for u, _ in pairs]),
                "item_id": torch.tensor([i for _, i in pairs]),
            }
        )
    )
    # Only training negatives need a sampler. Held-out interactions must not
    # affect its eligibility checks; full-sort evaluation uses explicit masks.
    sampler = Sampler(["train"], [history_dataset], "uniform")
    train_loader = TrainDataLoader(
        config, train, sampler.set_phase("train"), shuffle=True
    )

    class MaskedSequentialLoader(FullSortEvalDataLoader):
        """Supply history indices omitted by RecBole's sequential full-sort loader."""

        def __init__(self, config, data, sampler, exclusions):
            self.exclusions = exclusions
            super().__init__(config, data, sampler, shuffle=False)

        def collate_fn(self, index):
            interaction, _, positive_u, positive_i = super().collate_fn(index)
            pairs = [
                (row, item)
                for row, user in enumerate(interaction["user_id"].tolist())
                for item in self.exclusions[user]
            ]
            history = (
                torch.tensor([row for row, _ in pairs], dtype=torch.long),
                torch.tensor([item for _, item in pairs], dtype=torch.long),
            )
            return interaction, history, positive_u, positive_i

    valid_loader = MaskedSequentialLoader(config, valid, None, mapped_train)
    test_history = {
        u: set(history) | mapped_valid[u] for u, history in mapped_train.items()
    }
    test_loader = MaskedSequentialLoader(config, test, None, test_history)
    return SimpleNamespace(
        config=config,
        dataset=dataset,
        train_loader=train_loader,
        valid_loader=valid_loader,
        test_loader=test_loader,
        train=mapped_train,
        valid=mapped_valid,
        test=mapped_test,
        user_tokens=user_tokens,
        item_tokens=item_tokens,
        manifest_sha256=benchmark.manifest_sha256,
    )
