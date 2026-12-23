"""Tests of the pilot sample, the packs, the selection gates and the audit of EXP-032 iteration 02."""

import csv
import gzip
import json
import sys

import analyze_pilot as ap
import build_packs
import numpy as np
import pandas as pd
import prepare_pilot as pp
import pytest

ROOT = ap.ROOT
PILOT = ROOT / "data/local/exp032-i2"
SOURCE = ROOT / "data/local/exp033"
PARQUET = ROOT / "data/local/exp025-coldstart/reviews.parquet"
PUBLISHED = ap.EXP033 / "artifacts" / "analysis"


def read_tsv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


@pytest.mark.skipif(not PILOT.exists(), reason="pilot sample not built")
def test_frozen_sample_is_complete_and_disjoint():
    source, pilot = read_tsv(SOURCE / "manifest.tsv"), read_tsv(PILOT / "manifest.tsv")
    ids = {r["review_id"] for r in pilot}
    users = {r["user"] for r in pilot}
    assert len(ids) == len(pilot)
    assert ids == {r["review_id"] for r in source if r["user"] in users}
    by_cohort = {c: [r for r in pilot if r["cohort"] == c] for c in ("dense", "short")}
    assert (
        len(by_cohort["dense"]) == 6000
        and len({r["user"] for r in by_cohort["dense"]}) == 400
    )
    assert 1000 <= len(by_cohort["short"]) < 1005

    key = json.loads((pp.HERE / "artifacts/audit_key.json").read_text())
    assert len(key) == len({k["user"] for k in key.values()}) == 200
    assert sum(k["cohort"] == "short" for k in key.values()) == 100
    assert all(pp.in_h(k) for k in key.values())
    audit_ids = {k["review_id"] for k in key.values()}
    assert {r["review_id"] for r in pilot[:200]} == audit_ids
    blind = [
        r
        for path in sorted((pp.HERE / "artifacts/audit_batches").glob("audit_*.json"))
        for r in json.loads(path.read_text())["reviews"]
    ]
    assert [r["review_id"] for r in blind] == list(key)
    assert all(set(r) == {"review_id", "text"} for r in blind)
    shard_text = {}
    for path in (PILOT / "reviews").glob("*.jsonl"):
        for line in path.read_text().splitlines():
            record = json.loads(line)
            shard_text[record["review_id"]] = record["text"]
    assert all(
        r["text"] == shard_text[key[r["review_id"]]["review_id"]][:4500] for r in blind
    )
    assert all(len(pp.body(r["text"]).split()) >= 25 for r in blind)
    files = list((pp.HERE / "artifacts/audit_batches").glob("audit_*.json"))
    assert all(f.stat().st_size <= 45_000 for f in files)
    for line in (PILOT / "shards.sha256").read_text().splitlines():
        digest, name = line.split()
        assert pp.sha256(PILOT / name) == digest


def test_selection_is_user_complete_and_deterministic():
    rows, texts = [], {}
    for u in range(600):
        cohort, size = ("dense", 6) if u < 300 else ("short", 2)
        for i in range(size):
            rid = str(u * 10 + i)
            rows.append(
                {
                    "review_id": rid,
                    "user": f"u{u}",
                    "item": f"i{(u + i) % 97}",
                    "cohort": cohort,
                }
            )
            texts[rid] = "Title: x\n\n" + "word " * (30 if i % 2 == 0 else 3)
    subset, audit, availability = pp.select(
        rows, texts, dense_users=50, short_reviews=40, per_cohort=5
    )
    assert availability["dense"]["users"] >= 5
    users = {r["user"] for r in subset}
    assert len(subset) == sum(r["user"] in users for r in rows)
    assert len({r["user"] for r in subset if r["cohort"] == "dense"}) == 50
    assert len(audit) == len({r["user"] for r in audit}) == 10
    assert all(pp.in_h(r) and int(r["review_id"]) % 10 % 2 == 0 for r in audit)
    assert {r["review_id"] for r in subset[:10]} == {r["review_id"] for r in audit}
    assert (
        pp.select(rows, texts, dense_users=50, short_reviews=40, per_cohort=5)[0]
        == subset
    )


def test_audit_batches_split_by_size():
    small = [{"review_id": f"a{i}", "text": "x"} for i in range(200)]
    assert [len(json.loads(d)["reviews"]) for d in pp.batch_documents(small)] == [
        20
    ] * 10
    large = [{"review_id": f"a{i}", "text": "x" * 4500} for i in range(200)]
    documents = pp.batch_documents(large)
    sizes = [len(json.loads(d)["reviews"]) for d in documents]
    assert sum(sizes) == 200 and max(sizes) - min(sizes[:-1]) == 0
    assert all(len(d.encode()) <= 45_000 for d in documents)


STRICT = (
    "First find a phrase where the reviewer personally praises, criticizes or requests x. "
    "Without that phrase choose unknown. Describing the work or judging the whole title never qualifies. "
    "PREFERENCE. Which does the reviewer want?"
)


def fake_axis(i):
    order = ["very_low", "low", "middle", "high", "very_high"]
    return {
        "canonical_id": f"fake_axis_{i}",
        "slug": f"fake_{i}",
        "work": {
            "description": "d",
            "instructions": "WORK. How low or high is the film?",
            "criteria": {o: o for o in ["unknown", *reversed(order)]},
        },
        "preference": {
            "description": "d",
            "instructions": STRICT,
            "criteria": {o: o for o in ["unknown", "low_pole", "either", "high_pole"]},
        },
        "work_low_to_high": order,
    }


def build(tmp_path, axes):
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({"axes": axes}))
    return build_packs.build(questions, tmp_path, tmp_path / "packs_manifest.json")


def test_packs(tmp_path):
    manifest = build(tmp_path, [fake_axis(i) for i in range(7)])
    assert [p["n_questions"] for p in manifest["packs"]] == [10, 4]
    state = (build_packs.STATE).read_bytes()
    for name in ("features-pack-01", "features-pack-02", "features-all"):
        assert (tmp_path / name / "movies.state.txt").read_bytes() == state
    features = json.loads((tmp_path / "features-all/movies.json").read_text())[
        "features"
    ]
    assert len(features) == 14
    work, pref = features[0]["question"], features[1]["question"]
    assert list(work["criteria"]) == [
        "very_low",
        "low",
        "middle",
        "high",
        "very_high",
        "unknown",
    ]
    assert work["instructions"] == "WORK. How low or high is the film?"
    assert pref["instructions"] == STRICT
    values = manifest["features"]["work_fake_0"]["option_values"]
    assert list(values.values()) == [0, 0.25, 0.5, 0.75, 1]
    assert manifest["features"]["preference_fake_0"]["option_values"] == {
        "low_pole": 0,
        "either": 0.5,
        "high_pole": 1,
    }
    sys.path.insert(0, str(ROOT / "scripts"))
    import jev_cluster

    catalog, overrides, _ = jev_cluster._load_catalog(
        [tmp_path / "features-all/movies.json"]
    )
    selected = jev_cluster.resolve_features(["fake_0"], catalog, overrides)
    assert [f["id"] for f in selected] == ["work_fake_0", "preference_fake_0"]


def test_pack_field(tmp_path):
    axes = [fake_axis(i) | {"pack": 1 + i % 2} for i in range(4)]
    manifest = build(tmp_path, axes)
    assert [p["features"][::2] for p in manifest["packs"]] == [
        ["work_fake_0", "work_fake_2"],
        ["work_fake_1", "work_fake_3"],
    ]
    with pytest.raises(ValueError, match="every axis"):
        build_packs.assign_packs([axes[0], fake_axis(1)])
    with pytest.raises(ValueError, match="at most"):
        build_packs.assign_packs([{"pack": 1}] * 6)
    groups = ap.pack_of(manifest)
    assert groups["fake_0"] == groups["fake_2"] != groups["fake_1"]
    assert groups["humor_subtlety"] == groups["grounded_realism"] == "033-a"
    corr = pd.DataFrame(
        [
            ("fake_0", "fake_1", "work", 200, -0.2, False),
            ("fake_0", "fake_2", "work", 200, 0.6, True),
        ],
        columns=["axis_a", "axis_b", "side", "n_both", "r", "same_pack"],
    )
    summary = ap.pack_summary(corr, ["fake_0", "fake_1", "fake_2"])
    assert summary["work_same_pack"] == {"pairs": 1, "mean_abs_r": 0.6}
    assert summary["work_cross_pack"] == {"pairs": 1, "mean_abs_r": 0.2}


def test_star_group_metrics():
    n = 120
    frame = pd.DataFrame(
        {
            "user": [f"u{i % 10}" for i in range(n)],
            "item": [f"i{i // 10}" for i in range(n)],
            "rating": [1, 5, 4] * (n // 3),
            "preference_x": [1.0 if i % 10 < 5 else -1.0 for i in range(n)],
            "known_preference_x": 1.0,
        }
    )
    out = ap.star_group_metrics(frame, "x")
    assert (
        out["preference_n_stars12"],
        out["preference_n_stars3"],
        out["preference_n_stars45"],
    ) == (40, 0, 80)
    assert out["preference_viewer_icc_stars45"] > 0.9
    assert np.isnan(out["preference_viewer_icc_stars3"])
    assert np.isnan(out["preference_star_eta2_stars12"])  # one star value only
    assert out["preference_star_eta2_stars45"] == pytest.approx(0, abs=0.01)


def test_instruction_form():
    pack = json.loads(
        (build_packs.ITER1 / "features-movies-pilot-pack-b/movies.json").read_text()
    )
    for side, feature in zip(ap.SIDES, pack["features"][:2], strict=True):
        text = feature["question"]["instructions"]
        assert build_packs.check_instructions("violence_gore", side, text) == text
    for side, text in (
        ("work", "How gory?"),
        ("preference", "PREFERENCE. Accept both direct statements."),
        ("preference", STRICT.replace("PREFERENCE.", "")),
        ("preference", STRICT.replace("Without that phrase choose unknown.", "")),
    ):
        with pytest.raises(ValueError, match="instructions must"):
            build_packs.check_instructions("x", side, text)


def test_repeated_axes(tmp_path):
    axis = fake_axis(0) | {
        "slug": "humor_subtlety_v2",
        "canonical_id": "humor_subtlety_vs_crudeness",
    }
    assert "work_humor_subtlety_v2" in build(tmp_path, [axis])["features"]
    with pytest.raises(ValueError, match="canonical_id must be"):
        build_packs.make_pair(axis | {"canonical_id": "other"})
    values = {
        "humor_subtlety": [1.0, 1.0, -1.0, -1.0],
        "humor_subtlety_v2": [1.0, -1.0, -1.0, np.nan],
        "grounded_realism": [1.0, 0.5, -1.0, -0.5],
    }
    frame = pd.DataFrame(
        {
            column: np.nan_to_num(v)
            for slug, v in values.items()
            for column in ap.columns(slug).values()
        }
        | {
            f"known_{column}": np.where(np.isnan(v), 0.0, 1.0)
            for slug, v in values.items()
            for column in ap.columns(slug).values()
        }
    )
    out = ap.compare_repeated(frame, ["humor_subtlety_v2"])
    assert out.side.tolist() == ["work", "preference"]
    got = out.iloc[0]
    assert (got.n_both, got.stated_agreement, got.class_agreement) == (
        3,
        0.75,
        pytest.approx(2 / 3),
    )
    assert got.r_v1_v2 == pytest.approx(0.5)
    assert (got.n_v1_partner, got.n_v2_partner) == (4, 3)
    assert got.r_v1_partner > got.r_v2_partner


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"slug": "violence_gore"}, "collide"),
        ({"slug": "x" * 41}, "slug"),
        ({"slug": "Bad-Slug"}, "slug"),
        ({"work_low_to_high": ["low", "high"]}, "5 options"),
        (
            {
                "preference": {
                    "description": "d",
                    "instructions": "i",
                    "criteria": {"unknown": "u", "a": "a"},
                }
            },
            "preference",
        ),
    ],
)
def test_invalid_questions(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        build(tmp_path, [fake_axis(0) | change])


def row(**kwargs):
    base = {
        "role": "candidate",
        "work_coverage": 0.5,
        "preference_coverage": 0.2,
        "work_item_icc": 0.5,
        "preference_viewer_icc": 0.1,
        "preference_viewer_icc_lo": 0.05,
        "work_star_eta2": 0.1,
        "preference_star_eta2": 0.1,
    }
    return base | kwargs


def test_gate_boundaries():
    assert all(ap.gates(row()).values())
    assert ap.gates(row(work_coverage=0.05, preference_coverage=0))["gate_coverage"]
    assert not ap.gates(row(work_coverage=0.049, preference_coverage=0.049))[
        "gate_coverage"
    ]
    assert ap.gates(row(work_item_icc=0.30, preference_viewer_icc_lo=np.nan))[
        "gate_signal"
    ]
    assert ap.gates(row(work_item_icc=0.29, preference_viewer_icc_lo=0.001))[
        "gate_signal"
    ]
    assert not ap.gates(row(work_item_icc=0.29, preference_viewer_icc_lo=0.0))[
        "gate_signal"
    ]
    assert not ap.gates(row(preference_star_eta2=0.35))["gate_star"]
    assert not ap.gates(row(work_star_eta2=np.nan))["gate_star"]


def test_greedy_selection(monkeypatch):
    table = pd.DataFrame.from_dict(
        {
            "old": row(role="accepted_033"),
            "best": row(
                preference_viewer_icc=0.4, work_item_icc=0.9, preference_coverage=0.6
            ),
            "twin": row(
                preference_viewer_icc=0.3, work_item_icc=0.8, preference_coverage=0.5
            ),
            "like_old": row(
                preference_viewer_icc=0.9, work_item_icc=0.9, preference_coverage=0.9
            ),
            "rare_pair": row(),
            "weak": row(work_item_icc=0.1, preference_viewer_icc_lo=-0.1),
        },
        orient="index",
    )
    pairs = [
        ("old", "like_old", "work", 500, -0.70),
        ("best", "twin", "preference", 100, 0.75),
        ("old", "rare_pair", "preference", 99, 0.99),  # too few reviews to test
        ("old", "best", "work", 500, 0.69),
    ]
    corr = pd.DataFrame(pairs, columns=["axis_a", "axis_b", "side", "n_both", "r"])
    out = ap.select(table, corr, ["old"])
    assert out.decision.to_dict() == {
        "old": "accepted_033",
        "best": "selected",
        "twin": "rejected",
        "like_old": "rejected",
        "rare_pair": "selected",
        "weak": "rejected",
    }
    assert out.reason["twin"].startswith("redundant with best")
    assert out.reason["like_old"].startswith("redundant with old")
    assert out.reason["weak"] == "signal"
    assert out.mean_rank["best"] < out.mean_rank["twin"]
    monkeypatch.setattr(ap, "TARGET_NEW_AXES", 1)
    assert ap.select(table, corr, ["old"]).decision["rare_pair"] == "reserve"


def test_pilot_layout_and_audit(tmp_path):
    """Synthetic answers in out/pack-01/<shard>/ go through the loader and the audit."""
    build(tmp_path, [fake_axis(0)])
    manifest = pd.DataFrame({"review_id": ["1", "2", "3", "4"], "shard": "s"})
    (tmp_path / "reviews").mkdir()
    (tmp_path / "reviews/s.jsonl").write_text(
        "".join(
            json.dumps({"review_id": i, "text": "test"}) + "\n"
            for i in manifest.review_id
        )
    )
    schema_path = tmp_path / "features-pack-01/movies.json"
    schema = ap.analyze.read_schema(schema_path)
    picks = {
        "1": ("very_low", "low_pole"),
        "2": ("very_high", "unknown"),
        "3": ("unknown",) * 2,
        "4": ("middle", "either"),
    }
    out = tmp_path / "out/pack-01/s"
    out.mkdir(parents=True)
    with gzip.open(out / "answers.jsonl.gz", "wt") as stream:
        meta = {
            "stage": "complete",
            "reviews": 4,
            "limit": 0,
            "unit": "s",
            "recipe_id": "r",
            "model_id": "m",
        }
        stream.write(json.dumps({"meta": meta}) + "\n")
        for rid, pick in picks.items():
            answers = {
                q: {o: float(o == chosen) for o in options}
                for (q, options), chosen in zip(schema.items(), pick, strict=True)
            }
            record = {
                "dataset": "d",
                "review_id": rid,
                "start": 0,
                "end": 4,
                "answers": answers,
            }
            stream.write(json.dumps(record) + "\n")
    values, info = ap.load_answers(
        tmp_path, manifest, tmp_path / "out/pack-01", schema_path, "m", "d"
    )
    assert info["recipe_id"] == "r"
    frame = manifest.join(values, on="review_id")
    assert ap.stated_values(frame, "work_fake_0").tolist()[:2] == [-1, 1]

    key = {f"a00{i}": {"review_id": str(i)} for i in range(1, 5)}
    (tmp_path / "labels").mkdir()

    def label(i, work, pref):
        return {
            "review_id": f"a00{i}",
            "axes": [{"axis": "fake_axis_0", "work": work, "preference": pref}],
        }

    (tmp_path / "labels/x.json").write_text(
        json.dumps(
            {
                "labels": [
                    label(1, "low", "low"),
                    label(2, "low", "high"),
                    label(3, "mid", "unknown"),
                    {"review_id": "a004", "axes": []},
                ]
            }
        )
    )
    audit = ap.audit_table(
        frame, key, ap.load_labels(tmp_path / "labels"), {"fake_axis_0": "fake_0"}
    )
    work = audit[(audit.slug == "fake_0") & (audit.side == "work")].iloc[0]
    assert (work.unsupported_rate, work.miss_rate, work.direction_agreement) == (
        1.0,
        pytest.approx(1 / 3),
        0.5,
    )
    pref = audit[(audit.slug == "ALL") & (audit.side == "preference")].iloc[0]
    assert (pref.unsupported_rate, pref.miss_rate, pref.direction_agreement) == (
        0.5,
        0.5,
        1.0,
    )


@pytest.fixture(scope="module")
def frame033():
    """EXP-033 matched sample, loaded with the pilot loader and the same order as 033."""
    manifest = ap.analyze.read_manifest(SOURCE / "manifest.tsv")
    frame = manifest
    for pack, recipe in ap.RECIPES_033.items():
        schema = ap.analyze.EXP032 / f"features-movies-pilot-pack-{pack}/movies.json"
        values, _ = ap.load_answers(
            SOURCE,
            manifest,
            SOURCE / pack / "out",
            schema,
            ap.MODEL,
            ap.DATASET,
            recipe=recipe,
        )
        frame = frame.join(values, on="review_id")
    frame = ap.add_exp025(frame, PARQUET)
    return frame[frame.known_work_pace.notna()]


@pytest.mark.skipif(
    not (SOURCE / "a/out").exists() or not PUBLISHED.exists(),
    reason="033 outputs not available",
)
def test_reproduces_published_033_numbers(frame033):
    dense, short = (
        frame033[frame033.cohort == "dense"],
        frame033[frame033.cohort == "short"],
    )
    assert (len(dense), dense.user.nunique()) == (10740, 716)

    def published(name, **keys):
        table = pd.read_csv(PUBLISHED / f"{name}.csv")
        for column, value in ({"sample": "matched", "cohort": "dense"} | keys).items():
            table = table[table[column] == value]
        assert len(table) == 1
        return table.iloc[0]

    def near(a, b):
        return a == pytest.approx(b, abs=1e-6)

    for slug in ("grounded_realism", "humor_subtlety"):
        got = ap.axis_metrics(dense, short, slug)
        for side in ap.SIDES:
            q = f"{side}_{slug}"
            coverage = published("coverage", question=q)
            assert near(got[f"{side}_coverage"], coverage.review_coverage)
            assert near(
                got[f"{side}_coverage_short"],
                published("coverage", question=q, cohort="short").review_coverage,
            )
            assert near(got[f"{side}_star_eta2"], coverage.star_eta2)
            assert near(got[f"{side}_genre_eta2"], coverage.genre_eta2)
            assert near(
                got[f"{side}_split_half_r5"], published("stability", question=q, k=5).r
            )
        assert near(
            got["work_item_icc"],
            published("icc", question=f"work_{slug}", metric="item").icc,
        )
        assert near(
            got["preference_viewer_icc"],
            published(
                "icc", question=f"preference_{slug}", metric="user_item_adjusted"
            ).icc,
        )
    corr = ap.correlations(dense, ["pace", "grounded_realism"])
    for side, old in (("work", "work_pace"), ("preference", "preference_pace")):
        overlap = published(
            "overlap", question=f"{side}_grounded_realism", old_question=old
        )
        got = corr[corr.side == side].iloc[0]
        assert got.n_both == overlap.both_stated_n
        assert near(got.r, overlap.both_stated_r)
