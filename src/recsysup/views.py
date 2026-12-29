"""RecBole views of one stage: general interactions or sequential prefixes.

Both kinds share one evaluation loader: one query per user, the user's SET of
stage targets as positives, exactly the user's stage-train items masked, and
full-catalogue ranking. ``core.PROTOCOL`` keys are forced after the native
model defaults. A view holds only ``stage.train`` rows and ``stage.targets``;
other items enter the catalogue as tokens only (RecBole ``.item`` file).
"""

import sys
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from recsysup.core import OVERRIDABLE, PROTOCOL, StageData, stable_hash
from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.config import Config
from recbole.data.dataloader import FullSortEvalDataLoader, TrainDataLoader
from recbole.data.dataloader.abstract_dataloader import AbstractDataLoader
from recbole.data.dataset import Dataset, SequentialDataset
from recbole.data.interaction import Interaction
from recbole.sampler import Sampler
from recbole.utils import ModelType

KINDS = {"interactions": ModelType.GENERAL, "sequences": ModelType.SEQUENTIAL}


EVAL_SCORES = 1 << 22  # scores per evaluation batch (~470 users here)


def build_config(model: str, name: str, config_dict: dict) -> Config:
    """RecBole Config that ignores the process argv (RecBole reads --key=value from it)."""
    argv, sys.argv = sys.argv, sys.argv[:1]
    try:
        return Config(model=model, dataset=name, config_dict=config_dict)
    finally:
        sys.argv = argv


def stage_tokens(stage: StageData) -> tuple[dict[str, list[str]], dict[str, set[str]]]:
    """Per-user stage-train history (protocol order) and target set, validated."""
    histories: dict[str, list[str]] = {}
    targets: dict[str, set[str]] = {}
    for row in stage.train:
        histories.setdefault(row.user, []).append(row.item)
    for row in stage.targets:
        targets.setdefault(row.user, set()).add(row.item)
    if not histories or not targets or not set(targets) <= set(histories):
        raise ValueError("every evaluation user needs stage-train rows")
    if any(len(set(h)) != len(h) for h in histories.values()):
        raise ValueError("a stage-train (user, item) pair occurs more than once")
    if sum(map(len, targets.values())) != len(stage.targets):
        raise ValueError("an evaluation (user, item) pair occurs more than once")
    if any(t & set(histories[u]) for u, t in targets.items()):
        raise ValueError("evaluation targets overlap the user's stage-train items")
    return histories, targets


def query_identity(
    queries: Iterable[tuple[str, Iterable[str], Iterable[str]]], items
) -> str:
    """sha256 over sorted (user, sorted targets, sorted masks) and the item catalogue."""
    rows = sorted((u, sorted(t), sorted(m)) for u, t, m in queries)
    return stable_hash({"queries": rows, "items": sorted(items)})


class SetTargetLoader(FullSortEvalDataLoader):
    """One query row per user; positives are the user's target set, masks its stage-train items."""

    def __init__(self, config, queries, targets, masks):
        self.uid_field, self.iid_field = queries.uid_field, queries.iid_field
        self.targets, self.masks = targets, masks
        self.sample_size = len(queries)
        AbstractDataLoader.__init__(self, config, queries, None, shuffle=False)

    def _init_batch_size_and_step(self):
        # eval_batch_size counts scores, as in RecBole's general full-sort loader.
        self.step = max(self.config["eval_batch_size"] // self._dataset.item_num, 1)
        self.set_batch_size(self.step * self._dataset.item_num)

    def collate_fn(self, index):
        interaction = self._dataset[np.array(index)]
        users = interaction[self.uid_field].tolist()

        def flatten(sets):
            pairs = [(r, i) for r, u in enumerate(users) for i in sorted(sets[u])]
            return (
                torch.tensor([r for r, _ in pairs], dtype=torch.long),
                torch.tensor([i for _, i in pairs], dtype=torch.long),
            )

        return interaction, flatten(self.masks), *flatten(self.targets)


def right_padded(histories: dict[int, list[int]], n_users: int, max_len: int):
    """Last ``max_len`` items of each history, right-padded with 0; and lengths."""
    sequences = np.zeros((n_users, max_len), dtype=np.int64)
    lengths = np.zeros(n_users, dtype=np.int64)
    for user, history in histories.items():
        context = history[-max_len:]
        sequences[user, : len(context)] = context
        lengths[user] = len(context)
    return sequences, lengths


def train_contexts(native, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """[n_users, max_len] right-padded stage-train contexts (row 0 = PAD) and lengths."""
    return right_padded(native.histories, len(native.user_tokens), max_len)


def build_view(
    stage: StageData,
    kind: str,
    directory: Path,
    model: str,
    params: dict,
) -> SimpleNamespace:
    """Export ``stage`` for RecBole and build the train and evaluation loaders.

    ``model`` is a native RecBole model name (defaults and MODEL_TYPE);
    ``params`` are RecBole keys and may not set protocol or view keys.
    The catalogue is ``stage.items`` (all items of the split).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}")
    directory = Path(directory)
    name, sequential = directory.name, kind == "sequences"
    columns = (
        ["user_id", "item_id", "item_id_list"] if sequential else ["user_id", "item_id"]
    )
    view = {
        "data_path": str(directory.resolve().parent),
        "benchmark_filename": ["train"],
        "load_col": {"inter": columns, "item": ["item_id"]},
        "alias_of_item_id": ["item_id_list"] if sequential else None,
        "filter_inter_by_user_or_item": False,
        "user_inter_num_interval": "[0,inf)",
        "item_inter_num_interval": "[0,inf)",
        "eval_args": {"mode": "full", "order": "TO", "group_by": "user"},
        "worker": 0,
        "save_dataset": False,
        "save_dataloaders": False,
        "show_progress": False,
        "log_wandb": False,
    }
    clash = set(params) & ((set(PROTOCOL) - OVERRIDABLE) | set(view))
    protocol = {**PROTOCOL, **{k: params[k] for k in OVERRIDABLE & set(params)}}
    if clash:
        raise ValueError(f"params cannot set protocol or view keys: {sorted(clash)}")
    histories, targets = stage_tokens(stage)
    items = set(stage.items)
    if not {r.item for r in (*stage.train, *stage.targets)} <= items:
        raise ValueError("the catalogue misses stage items")
    directory.mkdir(parents=True, exist_ok=True)
    # RecBole's default (4096 scores) gives one user per eval batch: very slow.
    config = build_config(
        model, name, {"eval_batch_size": EVAL_SCORES, **params, **protocol, **view}
    )
    if config["MODEL_TYPE"] != KINDS[kind]:
        raise ValueError(f"{model} is not a {kind} model")

    (directory / f"{name}.item").write_text(
        "item_id:token\n" + "".join(f"{i}\n" for i in sorted(items)), encoding="utf-8"
    )
    with (directory / f"{name}.train.inter").open(
        "w", encoding="utf-8", newline="\n"
    ) as f:
        if sequential:
            max_len = config["MAX_ITEM_LIST_LENGTH"]
            f.write("user_id:token\titem_id:token\titem_id_list:token_seq\n")
            for user, h in histories.items():
                for j in range(1, len(h)):
                    f.write(f"{user}\t{h[j]}\t{' '.join(h[max(0, j - max_len) : j])}\n")
        else:
            f.write("user_id:token\titem_id:token\n")
            f.writelines(f"{r.user}\t{r.item}\n" for r in stage.train)

    dataset = (SequentialDataset if sequential else Dataset)(config)
    (train,) = dataset.build()
    user_tokens = dataset.field2id_token[dataset.uid_field]
    item_tokens = dataset.field2id_token[dataset.iid_field]
    if set(user_tokens[1:]) != set(histories) or set(item_tokens[1:]) != items:
        raise ValueError("RecBole changed the user or item catalogue")
    if len(train) != len(stage.train) - (len(histories) if sequential else 0):
        raise ValueError("RecBole changed the training rows")
    uid = dataset.field2token_id[dataset.uid_field]
    iid = dataset.field2token_id[dataset.iid_field]
    mapped = {uid[u]: [iid[i] for i in h] for u, h in histories.items()}
    mapped_targets = {uid[u]: {iid[i] for i in t} for u, t in targets.items()}

    # Negatives exclude exactly the stage-train items (prefix targets miss first items).
    pairs = [(u, i) for u, h in mapped.items() for i in h]
    used = Interaction(
        {
            dataset.uid_field: torch.tensor([u for u, _ in pairs]),
            dataset.iid_field: torch.tensor([i for _, i in pairs]),
        }
    )
    sampler = Sampler(["train"], [train.copy(used)], "uniform")
    train_loader = TrainDataLoader(
        config, train, sampler.set_phase("train"), shuffle=True
    )

    users = sorted(mapped_targets)
    queries = {dataset.uid_field: torch.tensor(users)}
    if sequential:
        sequences, lengths = right_padded(mapped, len(user_tokens), max_len)
        queries[dataset.item_id_list_field] = torch.from_numpy(sequences[users])
        queries[dataset.item_list_length_field] = torch.from_numpy(lengths[users])
    masks = {u: set(h) for u, h in mapped.items()}
    eval_loader = SetTargetLoader(
        config, train.copy(Interaction(queries)), mapped_targets, masks
    )
    native = SimpleNamespace(
        config=config,
        dataset=dataset,
        train_loader=train_loader,
        eval_loader=eval_loader,
        user_tokens=user_tokens,
        item_tokens=item_tokens,
        histories=mapped,
        eval_identity=loader_identity(eval_loader, user_tokens, item_tokens),
    )
    expected = query_identity(((u, targets[u], histories[u]) for u in targets), items)
    if native.eval_identity != expected:
        raise ValueError("the evaluation loader differs from the stage")
    return native


def loader_identity(loader, user_tokens, item_tokens) -> str:
    """Decode what the evaluation loader feeds the trainer into a query identity."""
    queries = []
    for interaction, (mask_u, mask_i), target_u, target_i in loader:
        for row, user in enumerate(interaction[loader.uid_field].tolist()):
            queries.append(
                (
                    str(user_tokens[user]),
                    [str(item_tokens[i]) for i in target_i[target_u == row].tolist()],
                    [str(item_tokens[i]) for i in mask_i[mask_u == row].tolist()],
                )
            )
    if len({u for u, _, _ in queries}) != len(queries):
        raise ValueError("a user has more than one evaluation query")
    return query_identity(queries, (str(t) for t in item_tokens[1:]))
