from dataclasses import replace

import pytest

from recsysup import spec as spec_module
from recsysup.core import stable_hash
from recsysup.datasets import DATASETS
from recsysup.spec import SEEDS, SpecError, explore_cell, filter_cells, load_spec

BASE = """
dataset = "toy-l2o-v1"
seeds = 2
confirm_seeds = 3
[params]
epochs = 50
"""
MF = """
[[arm]]
method = "mf"
params = { learning_rate = [0.001, 0.01], similarity_weight = [0, 0.1] }
profile = ["text", "noul"]
"""
REGISTRY = """
[text]
source = "minilm"
[noul]
source = "features"
table = "t"
"""


@pytest.fixture(autouse=True)
def registry(tmp_path, monkeypatch, toy_datasets):
    path = tmp_path / "profiles.toml"
    path.write_text(REGISTRY, encoding="utf-8")
    monkeypatch.setattr(spec_module, "PROFILES", path)
    monkeypatch.setattr(spec_module, "parse_profile", lambda name, raw: dict(raw))
    return path


def write(tmp_path, text, name="013-demo"):
    path = tmp_path / name / "spec.toml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_seeds_and_confirm_seeds(tmp_path):
    spec = load_spec(write(tmp_path, BASE + MF))
    assert spec.experiment == "013-demo"
    assert spec.seeds == SEEDS[:2]
    assert spec.confirm_seeds == SEEDS[2:5]
    explicit = BASE.replace("seeds = 2", "seeds = [7, 0]").replace(
        "confirm_seeds = 3", "confirm_seeds = 2"
    )
    spec = load_spec(write(tmp_path, explicit + MF))
    assert spec.seeds == (7, 0)
    assert spec.confirm_seeds == (1, 42)


def test_tiny_spec_defaults(tmp_path):
    spec = load_spec(write(tmp_path, 'dataset = "toy"\n[[arm]]\nmethod = "mf"\n'))
    assert spec.seeds == (0, 1, 42)
    assert spec.confirm_seeds == (7, 123, 2024)
    assert len(spec.cells) == 1 and spec.cells[0].variant == "mf"


@pytest.mark.parametrize(
    "seeds, confirm",
    [("[0, 1]", "[1, 5]"), ("[0, 0]", "2"), ("0", "2"), ("2", "[]"), ("true", "1")],
)
def test_invalid_seeds(tmp_path, seeds, confirm):
    text = BASE.replace("seeds = 2", f"seeds = {seeds}").replace(
        "confirm_seeds = 3", f"confirm_seeds = {confirm}"
    )
    with pytest.raises(SpecError):
        load_spec(write(tmp_path, text + MF))


def test_params_take_overall_model_and_method_keys(tmp_path):
    arm = """
[[arm]]
method = "sasrec"
profile = "text"
[arm.params]
n_heads = 2
hidden_dropout_prob = 0.2
similarity_weight = 1
neighbour_mode = "query"
[[arm]]
method = "mf"
params = { embedding_size = 8, l2 = [0, 1e-4] }
"""
    cells = load_spec(write(tmp_path, BASE + arm)).cells
    assert cells[0].variant == "sasrec-query+text"
    assert cells[0].params == {
        "MAX_ITEM_LIST_LENGTH": 50,
        "epochs": 50,
        "hidden_dropout_prob": 0.2,
        "n_heads": 2,
        "neighbour_mode": "query",
        "similarity_weight": 1.0,
    }
    # l2 = 0 is the default, so it does not form a second baseline.
    mf = load_spec(write(tmp_path, BASE + arm.replace("[0, 1e-4]", "0"))).cells
    assert [c.params["l2"] for c in cells[1:]] == [0.0, 1e-4]
    assert mf[1].cell_id == cells[1].cell_id
    with pytest.raises(SpecError, match="unknown parameter 'n_heads' for mf"):
        load_spec(write(tmp_path, BASE + arm.replace("embedding_size", "n_heads")))


def test_zero_weight_is_one_shared_baseline(tmp_path):
    plain = '\n[[arm]]\nmethod = "mf"\nparams = { learning_rate = [0.001, 0.01] }\n'
    spec = load_spec(write(tmp_path, BASE + MF + plain))
    variants = sorted(c.variant for c in spec.cells)
    # 2 learning rates x (baseline + 2 profiles); the plain arm adds nothing.
    assert variants == ["mf"] * 2 + ["mf+noul"] * 2 + ["mf+text"] * 2
    baseline = [c for c in spec.cells if c.variant == "mf"]
    assert all(c.profile_spec is None for c in baseline)
    assert all(c.params["similarity_weight"] == 0.0 for c in baseline)
    assert len(spec.stage1_cells()) == 6 * 2


def test_profile_names_resolve_from_registry(tmp_path, registry):
    spec = load_spec(write(tmp_path, BASE + MF))
    by_variant = {c.variant: c.profile_spec for c in spec.cells}
    assert by_variant["mf+text"] == {"source": "minilm"}
    assert by_variant["mf+noul"] == {"source": "features", "table": "t"}
    before = {c.run_key for c in spec.stage1_cells() if c.variant == "mf+text"}
    # Editing a registry entry changes the run keys that use it, nothing else.
    registry.write_text(REGISTRY.replace('"minilm"', '"minilm"\nunit_dedup = true'))
    edited = load_spec(write(tmp_path, BASE + MF))
    after = {c.run_key for c in edited.stage1_cells() if c.variant == "mf+text"}
    assert not before & after
    same = {c.run_key for c in spec.stage1_cells() if c.variant != "mf+text"}
    assert same <= {c.run_key for c in edited.stage1_cells()}


def test_shuffle_control_is_a_derived_profile_name(tmp_path):
    arm = MF.replace('profile = ["text", "noul"]', 'profile = ["text", "text+shuffle"]')
    cells = load_spec(write(tmp_path, BASE + arm)).stage1_cells()
    by_variant = {c.variant: c.profile_spec for c in cells}
    assert by_variant["mf+text"] == {"source": "minilm"}
    assert by_variant["mf+text+shuffle"] == {"source": "minilm", "shuffle": True}
    kept = filter_cells(cells, ["profile=text+shuffle"])
    assert {c.variant for c in kept} == {"mf+text+shuffle"}
    with pytest.raises(SpecError, match="unknown profile"):
        explore_cell("mf", "toy", {"similarity_weight": 0.1}, "nope+shuffle")


def test_profile_only_params_dropped_at_zero_weight(tmp_path):
    arm = """
[[arm]]
method = "sasrec"
params = { similarity_weight = [0, 0.1], neighbour_mode = ["query", "target"] }
profile = "text"
"""
    spec = load_spec(write(tmp_path, BASE + arm))
    baseline = [c for c in spec.cells if c.variant == "sasrec"]
    assert [c.params.get("neighbour_mode") for c in baseline] == [None]
    assert len(spec.cells) == 3


@pytest.mark.parametrize(
    "text, message",
    [
        ("extra = 1\n" + BASE + MF, "unknown keys"),
        (BASE + MF.replace('method = "mf"', 'method = "mf"\nname = "x"'), "unknown"),
        (BASE + MF.replace('method = "mf"', 'method = "bpr"'), "unknown method"),
        (BASE.replace("epochs = 50", "topk = [10]") + MF, "pipeline-owned"),
        (BASE.replace("epochs = 50", "seed = 1") + MF, "pipeline-owned"),
        (BASE + MF.replace("learning_rate", "epochs"), "repeats shared"),
        (BASE + MF.replace('profile = ["text", "noul"]', ""), "needs a profile"),
        (BASE + MF.replace("[0, 0.1]", "0"), "no similarity_weight > 0"),
        (BASE + MF.replace('["text", "noul"]', "1"), "list of names"),
        (BASE + MF.replace('"text", "noul"', '"text", "x"'), "unknown profile"),
        (BASE + MF.replace("[0, 0.1]", "[-1]"), ">= 0"),
        (BASE + MF.replace("learning_rate", "learning_rat"), "'learning_rate'"),
        (BASE + MF.replace("learning_rate", "MAX_ITEM_LIST_LENGTH"), "unknown param"),
        (BASE + MF.replace("learning_rate", "neighbour_mode"), "unknown param"),
        (BASE.replace("epochs = 50", "eval_args = {}") + MF, "pipeline-owned"),
        (BASE + MF.replace("[0.001, 0.01]", "[]"), "empty axis"),
        (BASE.replace('dataset = "toy-l2o-v1"', "") + MF, "misses keys"),
        (BASE + MF + "[profiles.text]\nsource = 'minilm'\n", "unknown keys"),
        (BASE + MF + "params = {", "spec.toml"),
    ],
)
def test_strict_validation(tmp_path, text, message):
    with pytest.raises(SpecError, match=message):
        load_spec(write(tmp_path, text))


def test_identities_are_stable_and_content_based(tmp_path):
    spec = load_spec(write(tmp_path, BASE + MF))
    again = load_spec(write(tmp_path, BASE + MF))
    assert [c.run_key for c in spec.stage1_cells()] == [
        c.run_key for c in again.stage1_cells()
    ]
    cell = spec.cells[0]
    changes = ({"seed": 1}, {"stage": 2}, {"epochs": 3}, {"selection": "x"})
    for change in (*changes, {"job_type": "smoke"}, {"job_type": "explore"}):
        other = replace(cell, **change)
        assert other.cell_id == cell.cell_id
        assert other.run_key != cell.run_key
    # Growing the spec keeps existing run keys (finished runs are reused).
    grown = load_spec(write(tmp_path, BASE + MF + '\n[[arm]]\nmethod = "lightgcn"\n'))
    assert {c.run_key for c in spec.stage1_cells()} < {
        c.run_key for c in grown.stage1_cells()
    }
    assert len(cell.cell_id) == len(cell.run_key) == 16


def test_cell_ids_cover_manifest_and_profile_inputs(tmp_path, monkeypatch):
    path = write(tmp_path, BASE + MF)
    before = {c.variant: c.cell_id for c in load_spec(path).cells}
    entry = DATASETS["toy-l2o-v1"]
    monkeypatch.setitem(
        DATASETS, "toy-l2o-v1", replace(entry, feature_tables={"t": "g" * 64})
    )
    table = {c.variant: c.cell_id for c in load_spec(path).cells}
    assert table["mf+noul"] != before["mf+noul"]  # new feature table
    assert table["mf+text"] == before["mf+text"] and table["mf"] == before["mf"]
    monkeypatch.setitem(DATASETS, "toy-l2o-v1", replace(entry, manifest_sha256="n"))
    manifest = {c.variant: c.cell_id for c in load_spec(path).cells}
    assert not set(manifest.values()) & set(before.values())  # new split


@pytest.mark.parametrize(
    "change, message",
    [
        ({"manifest_sha256": None}, "prepare-split toy-l2o-v1"),
        ({"feature_tables": {}}, "no feature table 't'"),
    ],
)
def test_unprepared_inputs_fail_at_plan_time(tmp_path, monkeypatch, change, message):
    entry = DATASETS["toy-l2o-v1"]
    monkeypatch.setitem(DATASETS, "toy-l2o-v1", replace(entry, **change))
    with pytest.raises(SpecError, match=message):
        load_spec(write(tmp_path, BASE + MF))


def test_unknown_dataset(tmp_path):
    with pytest.raises(SpecError, match="unknown dataset"):
        load_spec(write(tmp_path, BASE.replace("toy-l2o-v1", "nope") + MF))
    with pytest.raises(SpecError, match="unknown dataset"):
        explore_cell("mf", "nope", {})


def test_filter_cells(tmp_path):
    cells = load_spec(write(tmp_path, BASE + MF)).stage1_cells()
    assert {c.variant for c in filter_cells(cells, ["variant=mf+text"])} == {"mf+text"}
    kept = filter_cells(cells, ["profile=none", "params.learning_rate=1e-3"])
    assert {(c.variant, c.params["learning_rate"]) for c in kept} == {("mf", 0.001)}
    assert len(kept) == 2
    assert {c.seed for c in filter_cells(cells, ["seed=1"])} == {1}
    assert filter_cells(cells, ["method=mf", "profile=noul", "seed=0"]) == [
        c for c in cells if c.variant == "mf+noul" and c.seed == 0
    ]
    assert filter_cells(cells, ["params.missing=1"]) == []
    with pytest.raises(SpecError):
        filter_cells(cells, ["lambda=1"])


def test_explore_cell():
    cell = explore_cell(
        "mf", "toy", {"similarity_weight": 0.1, "epochs": 2}, "text", seed=3
    )
    assert (cell.stage, cell.seed, cell.job_type) == (1, 3, "explore")
    assert cell.experiment == "explore"
    assert cell.variant == "mf+text" and cell.profile_spec == {"source": "minilm"}
    plain = explore_cell("mf", "toy", {}, experiment="try-lr")
    assert plain.profile_spec is None and plain.params == {
        "l2": 0.0,
        "similarity_weight": 0.0,
    }
    with pytest.raises(SpecError, match="unknown profile"):
        explore_cell("mf", "toy", {"similarity_weight": 0.1}, "nope")
    with pytest.raises(SpecError, match="similarity_weight"):
        explore_cell("mf", "toy", {}, "text")
    with pytest.raises(SpecError, match="pipeline-owned"):
        explore_cell("mf", "toy", {"valid_metric": "MRR@10"})


def selection_for(spec, epochs=4):
    cell = next(c for c in spec.cells if c.variant == "mf")
    body = {
        "experiment": spec.experiment,
        "variants": {"mf": {"cell_id": cell.cell_id, "epochs": epochs, "n_cells": 2}},
        "stage1_run_keys": sorted(c.run_key for c in spec.stage1_cells()),
    }
    return {**body, "sha256": stable_hash(body)}


def test_stage2_cells_carry_selection(tmp_path):
    spec = load_spec(write(tmp_path, BASE + MF))
    selection = selection_for(spec)
    cells = spec.stage2_cells(selection)
    assert [c.seed for c in cells] == list(spec.confirm_seeds)
    assert {(c.stage, c.epochs, c.selection, c.n_cells_tuned) for c in cells} == {
        (2, 4, selection["sha256"], 2)
    }
    other = spec.stage2_cells(selection_for(spec, epochs=5))
    assert not {c.run_key for c in cells} & {c.run_key for c in other}
    assert cells[0].cell_id == next(c for c in spec.cells if c.variant == "mf").cell_id


def test_stage2_rejects_modified_or_stale_selection(tmp_path):
    spec = load_spec(write(tmp_path, BASE + MF))
    selection = selection_for(spec)
    with pytest.raises(SpecError, match="modified"):
        spec.stage2_cells({**selection, "variants": {}})
    grown = load_spec(write(tmp_path, BASE + MF + '\n[[arm]]\nmethod = "gru4rec"\n'))
    with pytest.raises(SpecError, match="select again"):
        grown.stage2_cells(selection)


def test_sequential_penalty_needs_mode_and_names_the_variant(tmp_path):
    arm = """
[[arm]]
method = "gru4rec"
profile = "text"
params = { similarity_weight = 0.1, MAX_ITEM_LIST_LENGTH = [20, 50] }
"""
    with pytest.raises(SpecError, match="neighbour_mode"):
        load_spec(write(tmp_path, BASE + arm))
    arm = arm.replace("0.1,", '0.1, neighbour_mode = ["query", "target"],')
    cells = load_spec(write(tmp_path, BASE + arm)).cells
    assert {c.variant for c in cells} == {"gru4rec-query+text", "gru4rec-target+text"}
    assert {c.params["MAX_ITEM_LIST_LENGTH"] for c in cells} == {20, 50}
    with pytest.raises(SpecError, match="integer"):
        load_spec(write(tmp_path, BASE + arm.replace("[20, 50]", "0")))


def test_mf_penalty_weighting_names_variant_and_strips_on_baseline(tmp_path):
    arm = """
[[arm]]
method = "mf"
profile = "text"
params = { similarity_weight = [0, 0.01], penalty_weighting = "inv_degree" }
"""
    cells = load_spec(write(tmp_path, BASE + arm)).cells
    by_v = {c.variant: c for c in cells}
    assert set(by_v) == {"mf", "mf-invdeg+text"}
    assert "penalty_weighting" not in by_v["mf"].params
    assert by_v["mf-invdeg+text"].params["penalty_weighting"] == "inv_degree"

    # Default MF cell_id is unchanged when penalty_weighting is omitted.
    plain = load_spec(write(tmp_path, BASE + MF)).cells
    plain_base = next(
        c for c in plain if c.variant == "mf" and c.params["learning_rate"] == 1e-3
    )
    assert "penalty_weighting" not in plain_base.params

    bad = arm.replace("inv_degree", "bogus")
    with pytest.raises(SpecError, match="penalty_weighting"):
        load_spec(write(tmp_path, BASE + bad))
