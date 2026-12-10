"""Store export -> graph round trip; held-out data never changes a stage-1 graph."""

from types import SimpleNamespace

import numpy as np
import pytest

import recsysup.profiles.graph as graph_module
from recsysup.core import Row, Split
from recsysup.extraction.store import Store
from recsysup.profiles import build_graph, export_feature_table, parse_profile
from recsysup.profiles.features import load_table
from recsysup.profiles.text import cache_path

DATASET = "toy-reviews-v1"
NOUL = ["durability", "simplicity"]
CHOICE = "demographics_parenthood"  # options: parent, not_parent, unknown
SCORE = "values_play"


def definition(feature_id):
    question = {"type": "noul", "criteria": {"true": "Yes", "false": "No"}}
    if feature_id == SCORE:
        question = {"type": "score", "criteria": ["l0", "l1", "l2", "l3", "l4"]}
    if feature_id == CHOICE:
        options = ("parent", "not_parent", "unknown")
        question = {"type": "choice", "criteria": {o: o for o in options}}
    question["instructions"] = "?"
    return {"id": feature_id, "version": 1, "description": "", "question": question}


def answer(feature_id, x):
    """A deterministic answer from a number x in [0, 1]."""
    if feature_id == SCORE:
        p = [1 - x, 0, 0, 0, x]
        return {"type": "score", "probabilities": {str(i): v for i, v in enumerate(p)}}
    if feature_id == CHOICE:
        p = {"parent": x, "not_parent": (1 - x) / 2, "unknown": (1 - x) / 2}
        return {"type": "choice", "choice": "parent", "probabilities": p}
    return {"type": "noul", "noul": x if feature_id == NOUL[0] else 1 - x}


# user -> rows (item, text, window values); the last two rows are valid and test.
DATA = {
    "u1": [("i1", "good tuner works", (0.9, 0.7)), ("i2", "fine", (0.8,)),
           ("i3", "valid one", (0.1,)), ("i4", "test one", (0.2,))],
    "u2": [("i1", "great strings", (0.6, 0.9)), ("i5", "   ", ()),
           ("i3", "valid two", (0.5,)), ("i6", "test two", (0.3,))],
    "u3": [("i2", "bad cable", (0.1,)), ("i5", "BAD cable!", (0.3,)),
           ("i6", "valid three", (0.9,)), ("i1", "test three", (0.9,))],
    "u4": [("i4", " ", ()), ("i3", "valid four", (0.7,)),
           ("i5", "test four", (0.4,))],
}  # fmt: skip


def make_split(data=DATA):
    rows = {"train": [], "valid": [], "test": []}
    texts, windows, rid = {}, {}, 0
    for user, entries in data.items():
        for position, (item, text, values) in enumerate(entries):
            row = Row(user, item, 10 * rid, str(rid))
            part = {len(entries) - 1: "test", len(entries) - 2: "valid"}.get(position)
            rows[part or "train"].append(row)
            texts[row.review_id], windows[row.review_id] = text, values
            rid += 1
    split = Split(
        "toy", "m" * 64, *(tuple(rows[p]) for p in ("train", "valid", "test"))
    )
    return split, texts, windows


def write_store(path, texts, windows, features):
    with Store(path) as store:
        recipe = store.register(
            "model", {}, [definition(f) for f in features], {"r": 1}
        )
        for rid, text in texts.items():
            digest = store.add_review(DATASET, rid, text)
            cuts = np.linspace(0, len(text), len(windows[rid]) + 1).astype(int)
            for x, start, end in zip(windows[rid], cuts, cuts[1:], strict=False):
                raw = {"answers": {f: answer(f, x) for f in features}}
                store.save(digest, recipe, int(start), int(end), {}, raw, "w")
    return recipe


def export(tmp_path, texts, windows, features, name="t"):
    store = tmp_path / f"{name}.sqlite"
    recipe = write_store(store, texts, windows, features)
    entry = SimpleNamespace(
        name="toy", directory="toy", store_dataset=DATASET, feature_tables={}
    )
    out = tmp_path / "root" / "toy" / "features" / f"{name}.npz"
    sha = export_feature_table(store, entry, recipe, features, out, review_ids=texts)
    entry.feature_tables[name] = sha
    return entry, out


def features_profile(features, **aggregation):
    defaults = {
        "noul": {"window": "max", "user": "mean"},
        "score": {},
        "choice": {"unknown_gate": False},
    }
    kinds = {
        "noul" if f in NOUL else ("score" if f == SCORE else "choice") for f in features
    }
    raw = {
        "source": "features",
        "features": features,
        "table": "t",
        "aggregation": {k: aggregation.get(k, defaults[k]) for k in kinds},
        "similarity": "cosine" if "noul" in kinds else "per_type",
        "graph": {"k": 2},
    }
    return parse_profile("p", raw)


def test_export_format_and_round_trip_values(tmp_path):
    _, texts, windows = make_split()
    entry, out = export(tmp_path, texts, windows, [*NOUL, SCORE, CHOICE])
    table = load_table(out, entry.feature_tables["t"])
    assert table["review_ids"].tolist() == sorted(texts)  # all splits, no filtering
    assert table["feature_ids"].tolist() == sorted([*NOUL, SCORE, CHOICE])
    assert table["types"].tolist() == ["choice", "noul", "noul", "score"]
    assert table["options"][0].tolist() == ["not_parent", "parent", "unknown", "", ""]
    assert len(table["window_review"]) == sum(len(v) for v in windows.values())
    first = table["values"][0]  # review "0", window 1, x = 0.9
    np.testing.assert_allclose(first[0, :3], [0.05, 0.9, 0.05], rtol=1e-6)
    assert first[1, 0] == pytest.approx(0.9) and np.isnan(first[1, 1:]).all()
    with pytest.raises(FileExistsError):
        export_feature_table(
            tmp_path / "t.sqlite", entry, "r", NOUL, out, review_ids=[]
        )


def test_noul_window_and_user_aggregation_by_hand(tmp_path):
    split, texts, windows = make_split()
    entry, _ = export(tmp_path, texts, windows, NOUL)
    stage = split.stage(1)
    seen = {}
    original = graph_module.feature_profiles

    def spy(profile, rows, users, table):
        seen["rows"] = rows
        seen["result"] = original(profile, rows, users, table)
        return seen["result"]

    graph_module.feature_profiles = spy
    try:
        graph = build_graph(
            features_profile(NOUL, noul={"window": "max", "user": "mean"}),
            stage, entry, seed=0, cache_dir=tmp_path, root=tmp_path / "root",
        )  # fmt: skip
    finally:
        graph_module.feature_profiles = original
    assert seen["rows"] is stage.train
    profiles, _, inputs = seen["result"]
    # u1: review 0 windows (.9, .7) -> max .9; review 1 -> .8; mean .85.
    # Columns: durability = x, simplicity = 1 - x.
    np.testing.assert_allclose(profiles[0], [0.85, (0.3 + 0.2) / 2], rtol=1e-6)
    # Every nonblank stage-train review contributes, held-out ones never do.
    train_ids = {r.review_id for r in stage.train}
    assert set(inputs) == {r for r in train_ids if texts[r].strip()}
    # u4 has only a blank train review: no evidence, zero profile, no edges.
    assert not profiles[3].any() and not graph.weights[3].any()
    assert not (graph.indices[graph.weights > 0] == 3).any()
    assert graph.info["stats"] == {
        "users": 4,
        "users_with_evidence": 3,
        "users_with_edges": 3,
        "contributing_reviews": 5,
        "edges": 6,
        "mean_degree": 1.5,
    }
    assert graph.info["source"] == {
        "table": "t",
        "table_sha256": entry.feature_tables["t"],
    }


def test_unit_dedup_and_mean_window(tmp_path):
    _, texts, windows = make_split()
    entry, out = export(tmp_path, texts, windows, NOUL)
    table = load_table(out, entry.feature_tables["t"])
    # One user with reviews 0, 8 and 9; 8 ("bad cable") and 9 ("BAD cable!")
    # normalize to the same text and form one unit.
    rows = tuple(Row("z", f"i{rid}", 0, rid) for rid in ("0", "8", "9"))
    profile = features_profile(NOUL, noul={"window": "mean", "user": "mean"})
    profiles, *_ = graph_module.feature_profiles(profile, rows, ["z"], table)
    # Window mean: review 0 = (.9 + .7) / 2 = .8; reviews 8, 9 = .1, .3.
    assert profiles[0, 0] == pytest.approx((0.8 + 0.1 + 0.3) / 3)
    dedup = {**profile, "unit_dedup": True}
    deduped, *_ = graph_module.feature_profiles(dedup, rows, ["z"], table)
    assert deduped[0, 0] == pytest.approx((0.8 + 0.2) / 2)


def test_mixed_per_type_graph_and_shuffle(tmp_path):
    split, texts, windows = make_split()
    entry, _ = export(tmp_path, texts, windows, [SCORE, CHOICE])
    stage = split.stage(1)
    profile = features_profile([SCORE, CHOICE])
    graph = build_graph(
        profile, stage, entry, seed=0, cache_dir=tmp_path, root=tmp_path / "root"
    )
    assert graph.user_tokens.tolist() == ["u1", "u2", "u3", "u4"]
    np.testing.assert_allclose(graph.weights.sum(1), [1, 1, 1, 0], rtol=1e-6)
    for u in range(4):
        assert u not in graph.indices[u, graph.weights[u] > 0]
    shuffled = build_graph(
        {**profile, "shuffle": True}, stage, entry, seed=1, cache_dir=tmp_path,
        root=tmp_path / "root",
    )  # fmt: skip
    assert not shuffled.weights[3].any()  # u4 (no evidence) stays out
    assert shuffled.info["spec_hash"] != graph.info["spec_hash"]
    assert shuffled.info["input_hash"] == graph.info["input_hash"]
    assert shuffled.info["shuffle_seed"] == 1 and graph.info["shuffle_seed"] is None


def test_heldout_mutation_leaves_stage1_graph_identical(tmp_path):
    split, texts, windows = make_split()
    features = [*NOUL, SCORE, CHOICE]
    entry, _ = export(tmp_path / "a", texts, windows, features)
    train_ids = {r.review_id for r in split.train}
    held = [r for r in texts if r not in train_ids]
    texts2 = {r: (t if r in train_ids else t + " changed") for r, t in texts.items()}
    windows2 = {r: (v if r in train_ids else (0.55, 0.01)) for r, v in windows.items()}
    assert held
    entry2, _ = export(tmp_path / "b", texts2, windows2, features)
    assert entry.feature_tables != entry2.feature_tables
    for profile in (
        features_profile(features),
        features_profile([SCORE, CHOICE]),
        {**features_profile(NOUL), "shuffle": True},
    ):
        graphs = [
            build_graph(
                profile, split.stage(stage), e, seed=3, cache_dir=tmp_path, root=root
            )
            for e, root in ((entry, tmp_path / "a/root"), (entry2, tmp_path / "b/root"))
            for stage in (1, 2)
        ]
        a1, a2, b1, b2 = graphs
        assert np.array_equal(a1.indices, b1.indices)
        assert np.array_equal(a1.weights, b1.weights)
        assert {**a1.info, "source": None} == {**b1.info, "source": None}
        # Stage 2 trains on VALID rows, so the mutation must be visible there.
        assert a2.info["input_hash"] != b2.info["input_hash"]


def test_export_rejects_incomplete_extraction(tmp_path):
    _, texts, windows = make_split()
    windows = {**windows, "0": ()}  # nonblank review without windows
    with pytest.raises(ValueError, match="no extraction windows"):
        export(tmp_path, texts, windows, NOUL)


def fake_encoder(calls):
    def encode(batch):
        calls.append(list(batch))
        return np.array([[t.count(c) + 0.1 for c in "aeiost"] for t in batch])

    return encode


def test_minilm_uses_only_stage_train_texts_and_caches(tmp_path):
    split, texts, _ = make_split()
    stage = split.stage(1)
    requested, calls = [], []

    def load_texts(entry, review_ids):
        requested.append(set(review_ids))
        return {r: texts[r] for r in review_ids}

    entry = SimpleNamespace(name="toy")
    profile = parse_profile("text", {"source": "minilm", "graph": {"k": 2}})
    kwargs = {"seed": 0, "cache_dir": tmp_path, "texts": load_texts}
    graph = build_graph(profile, stage, entry, encoder=fake_encoder(calls), **kwargs)
    train_ids = {r.review_id for r in stage.train}
    assert requested == [train_ids]
    encoded = [t for batch in calls for t in batch]
    assert sorted(encoded) == sorted(texts[r] for r in train_ids if texts[r].strip())
    assert graph.info["stats"]["contributing_reviews"] == len(encoded)
    assert not graph.weights[3].any()
    path = cache_path(tmp_path, stage.manifest_sha256, "cpu")
    assert path.exists() and not list(tmp_path.glob("*.tmp*"))
    # A full cache needs no encoder call and gives the same graph.
    again = build_graph(
        profile, stage, entry, encoder=fake_encoder(calls := []), **kwargs
    )
    assert calls == [] and again.info == graph.info
    assert np.array_equal(again.weights, graph.weights)
    # Changed held-out texts leave the stage-1 graph identical.
    held = {r: t + " zzz" for r, t in texts.items() if r not in train_ids}
    texts.update(held)
    mutated = build_graph(profile, stage, entry, encoder=fake_encoder([]), **kwargs)
    assert mutated.info == graph.info and np.array_equal(mutated.indices, graph.indices)
    # A changed train text conflicts with its cached embedding.
    texts[stage.train[0].review_id] = "edited"
    with pytest.raises(ValueError, match="cache"):
        build_graph(profile, stage, entry, encoder=fake_encoder([]), **kwargs)


def test_minilm_cache_key_covers_device_type_and_manifest(tmp_path):
    assert cache_path(tmp_path, "m" * 64, "cuda:0") == cache_path(
        tmp_path, "m" * 64, "cuda"
    )
    assert cache_path(tmp_path, "m" * 64, "cuda") != cache_path(
        tmp_path, "m" * 64, "cpu"
    )
    assert cache_path(tmp_path, "m" * 64, "cpu") != cache_path(
        tmp_path, "n" * 64, "cpu"
    )
    # Existing minilm cache filename must remain unchanged and distinct from new encoders.
    minilm_p = cache_path(tmp_path, "m" * 64, "cuda", source="minilm")
    qwen_p = cache_path(tmp_path, "m" * 64, "cuda", source="qwen3_06b")
    bge_p = cache_path(tmp_path, "m" * 64, "cuda", source="bge_base")
    assert minilm_p == cache_path(tmp_path, "m" * 64, "cuda")
    assert minilm_p.name.startswith("minilm-")
    assert qwen_p.name.startswith("qwen3_06b-")
    assert bge_p.name.startswith("bge_base-")
    assert len({minilm_p, qwen_p, bge_p}) == 3


def test_pool_hidden_modes():
    import torch

    from recsysup.profiles.text import pool_hidden

    tokens = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [9.0, 9.0]],
            [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
        ]
    )
    # Right-padded: row 0 has 2 tokens, row 1 has 3 tokens.
    right_mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    np.testing.assert_allclose(
        pool_hidden(tokens, right_mask, "masked_mean").numpy(),
        [[2.0, 3.0], [30.0, 40.0]],
    )
    np.testing.assert_allclose(
        pool_hidden(tokens, right_mask, "cls").numpy(),
        [[1.0, 2.0], [10.0, 20.0]],
    )
    np.testing.assert_allclose(
        pool_hidden(tokens, right_mask, "last_token").numpy(),
        [[3.0, 4.0], [50.0, 60.0]],
    )
    # Left-padded: row 0 has 1 pad then 2 tokens; last token is index -1 for both rows.
    left_mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
    np.testing.assert_allclose(
        pool_hidden(tokens, left_mask, "last_token").numpy(),
        [[9.0, 9.0], [50.0, 60.0]],
    )
    with pytest.raises(ValueError, match="unknown pooling"):
        pool_hidden(tokens, right_mask, "max")


def test_qwen3_profile_build_uses_own_cache_and_identity(tmp_path):
    split, texts, _ = make_split()
    stage = split.stage(1)
    entry = SimpleNamespace(name="toy")
    profile = parse_profile("qwen", {"source": "qwen3_06b", "graph": {"k": 2}})
    graph = build_graph(
        profile,
        stage,
        entry,
        seed=0,
        cache_dir=tmp_path,
        texts=lambda e, rids: {r: texts[r] for r in rids},
        encoder=fake_encoder([]),
    )
    assert graph.info["source"]["encoder"] == "Qwen/Qwen3-Embedding-0.6B"
    assert graph.info["source"]["pooling"] == "last_token"
    assert cache_path(
        tmp_path, stage.manifest_sha256, "cpu", source="qwen3_06b"
    ).exists()


def test_abtt3_csls_neighbours_positive_weights_and_dehubbing():
    from recsysup.profiles.graph import neighbours

    rng = np.random.default_rng(7)
    n, d = 30, 16
    # Shared cone direction + hub at row 0 (pure cone direction).
    cone = np.ones((1, d), dtype=np.float64) / np.sqrt(d)
    noise = rng.normal(size=(n, d)) * 0.25
    vecs = cone + noise
    vecs[0] = cone[0]  # artificial centroid hub
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    evidence = np.ones(n, dtype=bool)
    evidence[-1] = False  # user without evidence must stay zero-weight
    vecs[-1] = 0.0
    layout = [("vector", 0, d, -1)]

    raw_p = parse_profile("raw", {"source": "qwen3_06b", "graph": {"k": 3}})
    dehub_p = parse_profile(
        "dehub",
        {"source": "qwen3_06b", "graph": {"k": 3, "transform": "abtt3", "csls": True}},
    )
    raw_idx, _ = neighbours(vecs, evidence, layout, raw_p)
    dehub_idx, dehub_w = neighbours(vecs, evidence, layout, dehub_p)

    # Non-evidence user has zero weights; evidenced users with edges sum to 1 and are > 0.
    assert not dehub_w[-1].any()
    assert (dehub_w >= 0).all() and np.isfinite(dehub_w).all()
    row_sums = dehub_w[:-1].sum(axis=1)
    assert np.all(np.isclose(row_sums, 1.0, atol=1e-6) | np.isclose(row_sums, 0.0))

    # Synthetic centroid hub at index 0 should be chosen far less often after abtt3+csls.
    raw_hub_in = int((raw_idx[:-1] == 0).sum())
    dehub_hub_in = int((dehub_idx[:-1] == 0).sum())
    assert raw_hub_in > dehub_hub_in

    # Permutation invariance: shuffling evidenced rows produces exact same in-degree multiset.
    perm = np.arange(n)
    perm[:-1] = rng.permutation(n - 1)
    shuf_idx, _ = neighbours(vecs[perm], evidence, layout, dehub_p)
    assert sorted(np.bincount(dehub_idx[:-1].ravel(), minlength=n)) == sorted(
        np.bincount(shuf_idx[:-1].ravel(), minlength=n)
    )


def test_idf_similarity_weighting_downweights_high_degree_neighbours():
    from recsysup.profiles.graph import neighbours

    # User 0 has equal cosine similarity to user 1 (deg=2) and user 2 (deg=100).
    vecs = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    evidence = np.array([True, True, True])
    degrees = np.array([5, 2, 100], dtype=np.int64)
    layout = [("vector", 0, 2, -1)]
    prof = parse_profile(
        "idf", {"source": "qwen3_06b", "graph": {"k": 2, "weighting": "idf_similarity"}}
    )
    idx, w = neighbours(vecs, evidence, layout, prof, degrees=degrees)
    assert idx[0].tolist() == [1, 2]
    expected = np.array([1.0 / np.log1p(2), 1.0 / np.log1p(100)])
    expected /= expected.sum()
    np.testing.assert_allclose(w[0], expected, rtol=1e-6)
    assert w[0, 0] > w[0, 1]
    with pytest.raises(ValueError, match="degrees"):
        neighbours(vecs, evidence, layout, prof)
