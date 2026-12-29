"""Interactions and sequences views share masking, targets and metrics."""

import json
import math
import random
import sys
from contextlib import chdir
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from recsysup.core import PROTOCOL, Row, Split
from recsysup.training.engine import RunTrainer, metric_names
from recsysup.views import build_view, train_contexts

SASREC = {"MAX_ITEM_LIST_LENGTH": 3, "n_layers": 1, "hidden_size": 8, "inner_size": 8}
KINDS = {"interactions": ("BPR", {}), "sequences": ("SASRec", SASREC)}


def l2o_split(n_users=10, n_items=16, seed=0):
    rng = random.Random(seed)
    train, valid, test = [], [], []
    for u in range(n_users):
        items = rng.sample([f"i{k:02d}" for k in range(n_items)], rng.randint(5, 9))
        rows = [Row(f"u{u}", i, t // 2, f"{u}-{t}") for t, i in enumerate(items)]
        train += rows[:-2]
        valid.append(rows[-2])
        test.append(rows[-1])
    return Split("toy", "manifest", tuple(train), tuple(valid), tuple(test))


def catalogue(split):
    return {r.item for r in (*split.train, *split.valid, *split.test)}


@pytest.fixture(scope="module")
def views(tmp_path_factory):
    split = l2o_split()
    root = tmp_path_factory.mktemp("views")
    built = {}
    for stage in (1, 2):
        for kind, (model, params) in KINDS.items():
            directory = root / f"{kind}-{stage}" / "toy"
            native = build_view(
                split.stage(stage),
                kind,
                directory,
                model,
                params,
            )
            built[stage, kind] = native
    return split, built


def decoded_queries(native):
    users, items = native.user_tokens, native.item_tokens
    queries = {}
    for interaction, (mask_u, mask_i), target_u, target_i in native.eval_loader:
        for row, user in enumerate(interaction["user_id"].tolist()):
            assert users[user] not in queries
            queries[users[user]] = (
                {items[i] for i in target_i[target_u == row].tolist()},
                {items[i] for i in mask_i[mask_u == row].tolist()},
            )
    return queries


@pytest.mark.parametrize("stage", [1, 2])
def test_queries_targets_masks_and_identity(views, stage):
    split, built = views
    data = split.stage(stage)
    expected = {
        r.user: ({t.item for t in data.targets if t.user == r.user}, set())
        for r in data.train
    }
    for r in data.train:
        expected[r.user][1].add(r.item)
    for kind in KINDS:
        native = built[stage, kind]
        assert decoded_queries(native) == expected
        assert set(native.item_tokens[1:]) == catalogue(split)
    assert all(not t & m for t, m in expected.values())
    assert (
        built[stage, "interactions"].eval_identity
        == built[stage, "sequences"].eval_identity
    )
    if stage == 2:  # masks are TRAIN + VALID, targets TEST
        for user, (targets, masks) in expected.items():
            assert masks == {
                r.item for r in (*split.train, *split.valid) if r.user == user
            }
            assert targets == {r.item for r in split.test if r.user == user}


def test_identity_differs_between_stages(views):
    _, built = views
    assert built[1, "sequences"].eval_identity != built[2, "sequences"].eval_identity


def test_stage1_holds_no_test_row(views, tmp_path):
    split, built = views
    test_pairs = {(r.user, r.item) for r in split.test}
    for kind in KINDS:
        native = built[1, kind]
        users, items = native.user_tokens, native.item_tokens
        pairs = {(users[u], items[i]) for u, h in native.histories.items() for i in h}
        feat = native.train_loader.dataset.inter_feat
        for row, user in enumerate(feat["user_id"].tolist()):
            pairs.add((users[user], items[feat["item_id"][row].item()]))
            if kind == "sequences":
                pairs |= {
                    (users[user], items[i])
                    for i in feat["item_id_list"][row].tolist()
                    if i
                }
        for user, (targets, masks) in decoded_queries(native).items():
            pairs |= {(user, i) for i in targets | masks}
        assert pairs and not pairs & test_pairs
        directory = Path(native.config["data_path"])  # RecBole appends the name
        inter = (directory / "toy.train.inter").read_text().splitlines()[1:]
        for line in inter:
            user, *rest = line.split("\t")
            assert not {(user, i) for field in rest for i in field.split()} & test_pairs


@pytest.mark.parametrize("kind", list(KINDS))
def test_negatives_exclude_every_stage_train_item(views, kind):
    _, built = views
    native = built[1, kind]
    torch.manual_seed(0)
    sampled = 0
    for _ in range(20):
        for batch in native.train_loader:
            for user, negative in zip(
                batch["user_id"].tolist(), batch["neg_item_id"].tolist(), strict=True
            ):
                assert negative not in native.histories[user]
                sampled += 1
    assert sampled > 500


def test_sequence_prefixes_and_contexts_respect_max_len(views):
    _, built = views
    native = built[1, "sequences"]
    assert native.config["MAX_ITEM_LIST_LENGTH"] == 3
    feat = native.train_loader.dataset.inter_feat
    examples = set()
    for row, user in enumerate(feat["user_id"].tolist()):
        length = feat["item_length"][row].item()
        context = feat["item_id_list"][row][:length].tolist()
        examples.add((user, tuple(context), feat["item_id"][row].item()))
    expected = {
        (u, tuple(h[max(0, j - 3) : j]), h[j])
        for u, h in native.histories.items()
        for j in range(1, len(h))
    }
    assert examples == expected
    sequences, lengths = train_contexts(native, 3)
    assert lengths[0] == 0 and not sequences[0].any()
    for user, history in native.histories.items():
        assert sequences[user, : lengths[user]].tolist() == history[-3:]
    queries = native.eval_loader._dataset.inter_feat
    for row, user in enumerate(queries["user_id"].tolist()):
        assert queries["item_id_list"][row].tolist() == sequences[user].tolist()
        assert queries["item_length"][row].item() == lengths[user]


def test_protocol_is_forced_and_argv_ignored(tmp_path, monkeypatch):
    split = l2o_split()
    stage = split.stage(1)
    for key in ("topk", "data_path"):
        with pytest.raises(ValueError, match="protocol or view keys"):
            build_view(
                stage,
                "sequences",
                tmp_path / "x",
                "SASRec",
                {key: 1},
            )
    with pytest.raises(ValueError, match="not a interactions model"):
        build_view(
            stage,
            "interactions",
            tmp_path / "y",
            "SASRec",
            SASREC,
        )
    with pytest.raises(ValueError, match="catalogue"):
        build_view(
            replace(stage, items=("i00",)), "interactions", tmp_path / "z", "BPR", {}
        )
    monkeypatch.setattr(sys, "argv", [sys.argv[0], "--topk=[1]", "--epochs=7"])
    native = build_view(
        stage,
        "sequences",
        tmp_path / "g" / "toy",
        "GRU4Rec",
        {"MAX_ITEM_LIST_LENGTH": 4},
    )
    assert native.config["topk"] == PROTOCOL["topk"] and native.config["epochs"] != 7
    assert native.config["loss_type"] == "BPR"  # native GRU4Rec default is CE
    assert native.config["MAX_ITEM_LIST_LENGTH"] == 4


def test_overlapping_targets_are_rejected(tmp_path):
    split = l2o_split()
    bad = Split("toy", "m", split.train, (*split.valid[1:], split.train[0]), split.test)
    with pytest.raises(ValueError):
        build_view(
            bad.stage(1),
            "interactions",
            tmp_path / "t",
            "BPR",
            {},
        )


class FixedScores(torch.nn.Module):
    """Same item scores for every query, defined by raw item token."""

    def __init__(self, item_tokens, table):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))
        scores = [float(table.get(str(t), 0)) for t in item_tokens]
        self.register_buffer("scores", torch.tensor(scores))

    def full_sort_predict(self, interaction):
        return self.scores.expand(len(interaction), -1).clone()


def test_multi_target_metrics_identical_between_kinds(tmp_path):
    r = Row
    fillers = [f"x{k:02d}" for k in range(15)]
    split = Split(
        "toy",
        "m",
        (
            r("u1", "a", 1, "0"),
            r("u1", "b", 2, "1"),
            r("u1", "c", 3, "2"),
            r("u2", "b", 1, "3"),
            r("u2", "c", 1, "4"),
            r("u2", "a", 2, "5"),
            r("u3", "j", 1, "6"),
            r("u3", "a", 2, "7"),
            *(r("u3", x, 2, f"f{x}") for x in fillers),
        ),
        (
            r("u1", "d", 4, "8"),
            r("u2", "g", 3, "9"),
            r("u2", "h", 3, "10"),
            r("u3", "b", 3, "11"),
        ),
        (
            r("u1", "e", 5, "12"),
            r("u1", "f", 5, "13"),
            r("u2", "i", 4, "14"),
            r("u3", "c", 4, "15"),
        ),
    )
    # Masked items score highest, so wrong masking changes every metric.
    table = {
        "a": 100,
        "b": 99,
        "c": 98,
        "d": 97,
        "e": 10,
        "g": 9,
        "h": 8,
        "i": 7,
        "j": 6,
        "f": 5,
    }
    table.update({x: -k for k, x in enumerate(fillers)})  # no score ties
    per_user, summaries = {}, {}
    for kind, (model, params) in KINDS.items():
        native = build_view(
            replace(split.stage(2), items=tuple(sorted(table))),
            kind,
            tmp_path / kind / "toy",
            model,
            params,
        )
        out = tmp_path / f"{kind}.jsonl"
        # The evaluation that engine.fit runs after restoring a checkpoint.
        with chdir(tmp_path / kind):
            native.config["checkpoint_dir"] = str(tmp_path / kind)
            trainer = RunTrainer(native.config, FixedScores(native.item_tokens, table))
            summaries[kind] = trainer.evaluate_split(native, "test", out)
            trainer.tensorboard.close()
        per_user[kind] = {
            x["user_id"]: x for x in map(json.loads, out.read_text().splitlines())
        }
    assert summaries["interactions"] == pytest.approx(summaries["sequences"], abs=1e-12)
    assert per_user["interactions"] == per_user["sequences"]
    u1 = per_user["sequences"]["u1"]
    assert u1["top_items"][:6] == ["e", "g", "h", "i", "j", "f"]
    assert u1["relevant_items"] in (["e", "f"], ["f", "e"])
    idcg = 1 + 1 / math.log2(3)
    assert u1["metrics"]["recall@5"] == pytest.approx(0.5)
    assert u1["metrics"]["recall@10"] == pytest.approx(1.0)
    assert u1["metrics"]["ndcg@5"] == pytest.approx(1 / idcg)
    assert u1["metrics"]["ndcg@10"] == pytest.approx((1 + 1 / math.log2(7)) / idcg)
    # GAUC by hand. u1: targets e and f beat 19 and 15 of 19 other items; u2: i
    # beats 17 of 19; u3: c beats all. A user counts once per target.
    auc = {"u1": (19 + 15) / (2 * 19), "u2": 17 / 19, "u3": 1}
    gauc = (2 * auc["u1"] + auc["u2"] + auc["u3"]) / 4
    assert summaries["sequences"]["test/gauc"] == pytest.approx(gauc)


def test_gauc_is_the_mean_user_auc_over_unmasked_items(tmp_path):
    split = l2o_split(n_items=30)
    rng = random.Random(1)
    table = {item: rng.random() for item in catalogue(split)}
    seen, expected = {}, []
    for row in split.train:
        seen.setdefault(row.user, set()).add(row.item)
    for row in split.valid:  # one target per user
        others = set(table) - seen[row.user] - {row.item}
        below = sum(table[item] < table[row.item] for item in others)
        expected.append(below / len(others))
    for kind, (model, params) in KINDS.items():
        directory = tmp_path / kind
        native = build_view(split.stage(1), kind, directory / "toy", model, params)
        with chdir(directory):
            native.config["checkpoint_dir"] = str(directory)
            trainer = RunTrainer(native.config, FixedScores(native.item_tokens, table))
            result = trainer.evaluate_split(native, "valid")
            again = trainer.evaluate_split(native, "valid")
            per_epoch = trainer.evaluate(native.eval_loader, load_best_model=False)
            trainer.tensorboard.close()
        assert result["valid/gauc"] == pytest.approx(sum(expected) / len(expected))
        assert again == result
        # The evaluation of each epoch has the same metrics without GAUC.
        del result["valid/gauc"]
        assert metric_names(per_epoch, "valid") == result
        assert native.config["metrics"] == PROTOCOL["metrics"]
