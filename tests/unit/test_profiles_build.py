"""Store export -> graph round trip; held-out data never changes a stage-1 graph."""

import errno
import hashlib
import json
import shutil
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import recsysup.profiles.graph as graph_module
from recsysup.core import Graph, Row, Split, canonical_json
from recsysup.embeddings import embeddings_dir
from recsysup.extraction.store import Store
from recsysup.profiles import (
    build_graph,
    cached_graph,
    export_feature_table,
    parse_profile,
)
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


@pytest.fixture
def cached(tmp_path, monkeypatch):
    """``cached_graph`` on the real toy feature table; counts the builds."""
    split, texts, windows = make_split()
    entry, _ = export(tmp_path, texts, windows, NOUL)
    monkeypatch.setenv("RECSYSUP_DATA", str(tmp_path / "root"))
    builds = []

    def counted(*args, **kwargs):
        builds.append(kwargs["seed"])
        return build_graph(*args, **kwargs)

    monkeypatch.setattr(graph_module, "build_graph", counted)
    cache = tmp_path / "cache"

    def call(profile=None, stage=None, seed=0):
        return cached_graph(
            profile or features_profile(NOUL), stage or split.stage(1), entry,
            seed=seed, cache_dir=cache, device="cpu",
        )  # fmt: skip

    return SimpleNamespace(call=call, builds=builds, dir=cache, split=split)


def assert_same_graph(a, b):
    for name in ("user_tokens", "indices", "weights"):
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y)
    assert a.info == b.info


def test_cached_graph_is_built_once_and_loads_equal(cached, capsys):
    built = cached.call()
    (path,) = cached.dir.iterdir()  # no temporary file stays
    assert capsys.readouterr().out == f"graph: built, saved: {path}\n"
    loaded = cached.call()
    assert capsys.readouterr().out == f"graph: loaded: {path}\n"
    assert cached.builds == [0] and loaded is not built
    assert built.info["stats"]["edges"] > 0
    assert_same_graph(loaded, built)
    # The digest definition is fixed: W&B runs record it as graph_sha256.
    digest = hashlib.sha256(canonical_json(["u1", "u2", "u3", "u4"]).encode())
    digest.update(built.indices.tobytes() + built.weights.tobytes())
    assert built.info["graph_hash"] == digest.hexdigest()


def test_seeds_share_only_unshuffled_graphs(cached):
    assert_same_graph(cached.call(seed=0), cached.call(seed=1))
    assert cached.builds == [0]
    shuffled = {**features_profile(NOUL), "shuffle": True}
    graphs = [cached.call(shuffled, seed=seed) for seed in (0, 1, 0, 1)]
    assert cached.builds == [0, 0, 1]
    assert [g.info["shuffle_seed"] for g in graphs] == [0, 1, 0, 1]
    assert len(list(cached.dir.iterdir())) == 3


def test_graph_key_covers_everything_that_determines_the_graph(tmp_path, monkeypatch):
    stage = make_split()[0].stage(1)
    entry = SimpleNamespace(name="toy", feature_tables={"t": "a" * 64})
    profile = features_profile(NOUL)

    def path(profile=profile, stage=stage, entry=entry, seed=0, device="cpu"):
        return graph_module.graph_path(
            profile, stage, entry, seed=seed, cache_dir=tmp_path, device=device
        )

    paths = [
        path(),
        path({**profile, "graph": {**profile["graph"], "k": 3}}),
        path({**profile, "graph": {**profile["graph"], "min_similarity": 0.5}}),
        path({**profile, "unit_dedup": True}),
        path({**profile, "shuffle": True}),
        path({**profile, "shuffle": True}, seed=1),
        path(stage=replace(stage, stage=2)),
        path(stage=replace(stage, manifest_sha256="n" * 64)),
        path(entry=SimpleNamespace(name="toy", feature_tables={"t": "b" * 64})),
    ]
    assert path() == path(seed=1) == path(device="cuda") == paths[0]
    monkeypatch.setattr(graph_module, "code_sha256", lambda: "changed")
    paths.append(path())
    assert len(set(paths)) == len(paths)


def test_minilm_graph_key_covers_device_type_and_store(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYSUP_DATA", str(tmp_path / "root"))
    stage = make_split()[0].stage(1)
    entry = SimpleNamespace(name="toy", store_dataset=DATASET)
    profile = parse_profile("text", {"source": "minilm", "graph": {"k": 2}})

    def path(device="cpu"):
        return graph_module.graph_path(
            profile, stage, entry, seed=0, cache_dir=tmp_path, device=device
        )

    paths = [path(), path("cuda")]
    assert path("cuda:0") == path("cuda")
    store = embeddings_dir(DATASET, "all-MiniLM-L6-v2") / "embeddings.npz"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"one")
    paths.append(path())
    # A killed `compute_embeddings` leaves a new store with the old metadata.
    metadata = json.dumps({"embeddings_sha256": hashlib.sha256(b"one").hexdigest()})
    store.with_name("metadata.json").write_text(metadata)
    assert path() == paths[-1]
    store.write_bytes(b"two")
    paths.append(path())
    assert len(set(paths)) == len(paths)
    store.unlink()
    assert path() == paths[0]


def test_cached_minilm_graph_uses_the_store_in_its_key(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYSUP_DATA", str(tmp_path / "root"))
    split, texts, _ = make_split()
    monkeypatch.setattr(
        "recsysup.datasets.raw_texts", lambda entry, ids: {r: texts[r] for r in ids}
    )
    encoder = fake_encoder(calls := [])
    monkeypatch.setattr(graph_module, "default_encoder", lambda device: encoder)
    entry = SimpleNamespace(name="toy", store_dataset=DATASET)
    profile = parse_profile("text", {"source": "minilm", "graph": {"k": 2}})

    def call():
        return cached_graph(
            profile, split.stage(1), entry, seed=0, cache_dir=tmp_path, device="cpu"
        )

    encoded = call()
    assert calls and encoded.info["source"] == graph_module.IDENTITY
    calls.clear()
    # A store with other vectors gives another graph; it is not taken from the cache.
    ids = sorted(r for r, text in texts.items() if text.strip())
    vectors = np.random.default_rng(0).random((len(ids), 6), dtype=np.float32)
    store = embeddings_dir(DATASET, "all-MiniLM-L6-v2") / "embeddings.npz"
    store.parent.mkdir(parents=True)
    digests = [hashlib.sha256(texts[r].encode()).hexdigest() for r in ids]
    np.savez(store, review_ids=ids, text_sha256=digests, vectors=vectors)
    stored = call()
    assert calls == []
    assert stored.info["graph_hash"] != encoded.info["graph_hash"]
    assert_same_graph(call(), stored)


def test_code_digest_covers_the_graph_sources(tmp_path):
    source = Path(graph_module.__file__).parents[1]
    shutil.copytree(source / "profiles", tmp_path / "0" / "profiles")
    names = ("core.py", "datasets.py", "embeddings.py")
    for name in names:
        shutil.copy(source / name, tmp_path / "0" / name)
    digests = [graph_module.code_sha256(), graph_module.code_sha256(tmp_path / "0")]
    assert digests[0] == digests[1]
    modules = sorted(p.name for p in (source / "profiles").glob("*.py"))
    assert {"graph.py", "text.py", "features.py", "aggregate.py"} <= set(modules)
    for i, name in enumerate([*names, *(f"profiles/{m}" for m in modules)], 1):
        package = tmp_path / str(i)  # a new path: the digest is cached per package
        shutil.copytree(tmp_path / "0", package)
        with (package / name).open("a") as file:
            file.write("# changed\n")
        digests.append(graph_module.code_sha256(package))
    assert len(set(digests)) == len(digests) - 1


def truncate(path):
    path.write_bytes(path.read_bytes()[:-100])


def change_weights(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["weights"] = arrays["weights"][:, ::-1] * 0.5
    np.savez_compressed(path, **arrays)


def drop_info(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: v for k, v in data.items() if k != "info"}
    np.savez_compressed(path, **arrays)


@pytest.mark.parametrize(
    "damage", [truncate, change_weights, drop_info, lambda path: path.write_bytes(b"")]
)
def test_damaged_graph_file_is_rebuilt_and_replaced(cached, capsys, damage):
    built = cached.call()
    (path,) = cached.dir.iterdir()
    damage(path)
    assert_same_graph(cached.call(), built)
    assert cached.builds == [0, 0]
    assert "ignoring graph" in capsys.readouterr().err
    assert_same_graph(cached.call(), built)  # the new file is valid
    assert cached.builds == [0, 0] and list(cached.dir.iterdir()) == [path]


@pytest.mark.parametrize("step", ["mkdir", "write", "replace"])
def test_failed_write_still_returns_the_graph(cached, monkeypatch, capsys, step):
    def full(*args, **kwargs):
        if step == "write":
            args[0].write(b"partial")
        raise OSError(errno.ENOSPC, "No space left on device")

    if step == "mkdir":
        monkeypatch.setattr(Path, "mkdir", full)
    elif step == "write":
        monkeypatch.setattr(graph_module.np, "savez_compressed", full)
    else:
        monkeypatch.setattr(graph_module.os, "replace", full)
    graph = cached.call()
    assert graph.info["stats"]["edges"] > 0
    output = capsys.readouterr()
    assert "No space left" in output.err and "NOT saved" in output.out
    assert not cached.dir.exists() or not list(cached.dir.iterdir())


def test_graph_of_a_run_that_finished_first_is_used(cached, monkeypatch):
    stage = cached.split.stage(1)
    other = graph_module.build_graph

    def slow_build(profile, stage, entry, **kwargs):
        graph = other(profile, stage, entry, **kwargs)
        # Meanwhile another machine saves a graph with other last float bits.
        weights = np.nextafter(graph.weights, 0, dtype=np.float32)
        digest = graph_module.graph_digest(graph.user_tokens, graph.indices, weights)
        first = replace(
            graph, weights=weights, info={**graph.info, "graph_hash": digest}
        )
        path = graph_module.graph_path(profile, stage, entry, **kwargs)
        assert graph_module.save_graph(first, path)
        slow_build.first = first
        return graph

    monkeypatch.setattr(graph_module, "build_graph", slow_build)
    assert_same_graph(cached.call(stage=stage), slow_build.first)


def test_graph_is_not_saved_when_its_key_changed_during_the_build(cached, monkeypatch):
    original = graph_module.build_graph

    def build(*args, **kwargs):
        monkeypatch.setattr(graph_module, "code_sha256", lambda: "changed")
        return original(*args, **kwargs)

    monkeypatch.setattr(graph_module, "build_graph", build)
    assert cached.call().info["stats"]["edges"] > 0
    assert not cached.dir.exists()


def test_cache_stores_every_graph_field(cached):
    cached.call()
    (path,) = cached.dir.iterdir()
    with np.load(path, allow_pickle=False) as data:
        stored = set(data.files)
    names = {field.name for field in fields(Graph)}
    assert stored == names, (
        f"the graph cache drops or misses Graph fields {sorted(stored ^ names)}: "
        "update save_graph and load_graph in recsysup/profiles/graph.py"
    )
