"""Score the EXP-032 iteration 02 pilot: axis metrics, selection gates, greedy choice, audit.

Run from the repository root with Python 3.12, PYTHONPATH=<site-packages>:src, after the pilot outputs
are in data/local/exp032-i2/out/pack-XX/<shard>/answers.jsonl.gz.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[2]
ROOT = HERE.parents[4]
EXP033 = EXPERIMENTS / "033-movies-feature-screening"
EDA_REL = "025-cross-domain-profiles/profile-eda"
# EXP-025 code is not on this branch: fall back to the main checkout that owns data/local (read-only).
if not (EXPERIMENTS / EDA_REL).exists():
    sys.dont_write_bytecode = True
    sys.path.append(
        str(
            (ROOT / "data/local").resolve().parents[1]
            / "research/experiments"
            / EDA_REL
        )
    )
sys.path.insert(0, str(EXP033))
import analyze
from eda import leave_one_out_residual, split_profile_r

# Selection gates of agent.md (fixed before the pilot).
KNOWN = 0.5  # an answer counts as stated above this known probability (--known)
MIN_COVERAGE = 0.05  # work or preference stated, share of dense reviews
MIN_WORK_ICC = 0.30  # work film ICC ...
MIN_PREF_ICC_LO = (
    0.0  # ... or lower 95% bound of the preference viewer ICC strictly above this
)
MAX_STAR_ETA2 = 0.35  # strictly below, for work and for preference
MAX_ABS_R = 0.70  # strictly below, work-work and preference-preference
MIN_R_N = 100  # both stated
TARGET_NEW_AXES = 27  # agent.md target: the greedy choice stops here
# Audit flags: reported, not a gate.
FLAG_UNSUPPORTED = 0.20
FLAG_MISS = 0.50
FLAG_AGREEMENT = 0.60
FLAG_MIN_N = 5
STAR_GROUPS = {"12": (1, 2), "3": (3,), "45": (4, 5)}
MIN_STAR_GROUP_N = (
    30  # stated preferences needed for the descriptive within-star numbers
)
MIN_ICC_GROUPS = 8  # as icc_weak_support in 033
# EXP-025 asked these four in core12 and the other four axes in addon-v2.
CORE12_AXES = {"pace", "complexity", "intensity", "originality"}
CLASS_CUT = 0.4  # stated score below -0.4 is low, above 0.4 high (033 analyze.py)

KEEP_033 = [
    "grounded_realism",
    "violence_gore",
    "franchise_continuity",
    "vintage_era_style",
]
DEFER_033 = ["humor_subtlety", "adaptation_fidelity"]
# Asked again as <slug>_v2 (a candidate); the 033 answers are only reported next to it.
REPEATED = {
    "humor_subtlety": ("humor_subtlety_v2", "grounded_realism"),
    "adaptation_fidelity": ("adaptation_fidelity_v2", "franchise_continuity"),
}
DROP_033 = [
    "emotional_sentimentality",
    "irreverent_profanity",
    "ending_optimism",
    "disturbing_dread",
]
RECIPES_033 = {
    "a": "b901790e17a7ef39e08b3a9d458cdab6e488dca4fceba80630ade839dbda8b33",
    "b": "264f43df57f045e11a859eb5abd891dc6f84f5f9a4545d9eb81714607f5392b8",
}
MODEL = "clef-flash-q4km-llama-b12676-025"
DATASET = "amazon-2014-raw5-exp025:movies"
SIDES = ("work", "preference")


def columns(slug):
    """Feature columns of one axis: {side: column}."""
    old = {"work": analyze.WORK, "preference": analyze.PREF}
    return {side: old[side].get(slug, f"{side}_{slug}") for side in SIDES}


def load_answers(
    root, manifest, out_dir, schema_path, model, dataset, ids=None, recipe=None
):
    """One pack: q and known_q per review id, from <out_dir>/<shard>/answers.jsonl.gz."""
    schema = analyze.read_schema(schema_path)
    wanted = set(manifest.review_id) if ids is None else set(ids)
    rows, shas = {}, {}
    for shard, part in manifest.groupby("shard", sort=False):
        if not wanted.intersection(part.review_id):
            continue
        texts = analyze.read_texts(
            root / "reviews" / f"{shard}.jsonl", part.review_id.tolist()
        )
        path = out_dir / shard / "answers.jsonl.gz"
        if recipe is None:
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                recipe = json.loads(stream.readline())["meta"]["recipe_id"]
        answers, _, _ = analyze.read_answers(
            path, texts, schema, recipe, model, dataset
        )
        rows.update((rid, row) for rid, row in answers.items() if rid in wanted)
        shas[shard] = analyze.sha256(path)
    if wanted - rows.keys():
        raise ValueError(
            f"{out_dir}: {len(wanted - rows.keys())} reviews without answers"
        )
    return pd.DataFrame.from_dict(rows, orient="index"), {
        "recipe_id": recipe,
        "answers_sha256": shas,
    }


def add_exp025(frame, parquet):
    """Attach EXP-025 answers and top genre by exact review id; unmatched reviews stay NaN."""
    matched = analyze.match_old(frame, parquet).set_index("review_id")
    cols = [*analyze.OLD_AXES, *(f"known_{q}" for q in analyze.OLD_AXES), "top_genre"]
    return frame.join(matched[cols], on="review_id")


def stated_values(part, column):
    """Score of stated answers (known_q > KNOWN) in [-1, 1], else NaN."""
    known = part[f"known_{column}"]
    return part[column] / known.where(known > KNOWN)


def axis_metrics(dense, short, slug):
    cols = columns(slug)
    users, items = dense.user.to_numpy(), dense.item.to_numpy()
    out = {}
    for side, column in cols.items():
        values = stated_values(dense, column)
        out[f"{side}_coverage"] = values.notna().mean()
        out[f"{side}_coverage_short"] = stated_values(short, column).notna().mean()
        out[f"{side}_n_stated"] = int(values.notna().sum())
        out[f"{side}_star_eta2"] = analyze.association(values, dense.rating)[2]
        out[f"{side}_genre_eta2"] = analyze.association(values, dense.top_genre)[2]
    work = stated_values(dense, cols["work"]).to_numpy()
    icc = analyze.icc_summary(work, items, np.random.default_rng(analyze.SEED))
    out |= {"work_item_icc": icc["icc"], "work_item_icc_groups": icc["icc_groups"]}
    pref = stated_values(dense, cols["preference"]).to_numpy()
    available = np.isfinite(pref)
    residual = np.full(len(dense), np.nan)
    residual[available] = leave_one_out_residual(pref[available], items[available])
    icc = analyze.icc_summary(residual, users, np.random.default_rng(analyze.SEED))
    out |= {
        "preference_viewer_icc": icc["icc"],
        "preference_viewer_icc_lo": icc["icc_lo"],
        "preference_viewer_icc_hi": icc["icc_hi"],
        "preference_viewer_icc_groups": icc["icc_groups"],
    }
    use = dense.groupby("user").user.transform("size") >= 10
    with np.errstate(divide="ignore", invalid="ignore"):
        r = split_profile_r(
            dense.loc[use, list(cols.values())].to_numpy(),
            dense.user[use],
            5,
            np.random.default_rng(analyze.SEED),
            n_draws=analyze.N_SPLIT,
        )
    out |= {"work_split_half_r5": r[0], "preference_split_half_r5": r[1]}
    return out


def star_group_metrics(dense, slug):
    """Preference viewer ICC and star eta2 inside each star group (descriptive, not a gate)."""
    column = columns(slug)["preference"]
    out = {}
    for name, stars in STAR_GROUPS.items():
        part = dense[dense.rating.isin(stars)]
        values = stated_values(part, column)
        available = values.notna().to_numpy()
        n = int(available.sum())
        icc, eta2 = np.nan, np.nan
        if n >= MIN_STAR_GROUP_N:
            # Film means are taken among reviews of the same star group.
            residual = np.full(len(part), np.nan)
            residual[available] = leave_one_out_residual(
                values.to_numpy()[available], part.item.to_numpy()[available]
            )
            summary = analyze.icc_summary(
                residual, part.user.to_numpy(), np.random.default_rng(analyze.SEED)
            )
            if summary["icc_groups"] >= MIN_ICC_GROUPS:
                icc = summary["icc"]
            if len(stars) > 1:
                eta2 = analyze.association(values, part.rating)[2]
        out |= {
            f"preference_n_stars{name}": n,
            f"preference_viewer_icc_stars{name}": icc,
        }
        if len(stars) > 1:
            out[f"preference_star_eta2_stars{name}"] = eta2
    return out


def compare_repeated(dense, new):
    """033 (v1) against new (v2) answers of the repeated axes, and both against the 033 partner.

    v1 shared its request with the partner, v2 did not. The wording of v2 also differs.
    """
    rows = []
    for v1, (v2, partner) in REPEATED.items():
        if v2 not in new:
            continue
        for side in SIDES:
            old, fresh, other = (
                stated_values(dense, columns(s)[side]) for s in (v1, v2, partner)
            )
            both = old.notna() & fresh.notna()
            classes = [[score_class(x, side) for x in v[both]] for v in (old, fresh)]
            n_both, r = analyze.correlation(old, fresh)
            row = {
                "axis": v1,
                "side": side,
                "reviews": len(dense),
                "v1_coverage": old.notna().mean(),
                "v2_coverage": fresh.notna().mean(),
                "stated_agreement": (old.notna() == fresh.notna()).mean(),
                "n_both": n_both,
                "r_v1_v2": r,
                "class_agreement": np.mean(np.equal(*classes))
                if both.any()
                else np.nan,
                "partner": partner,
            }
            for name, values in (("v1", old), ("v2", fresh)):
                row[f"n_{name}_partner"], row[f"r_{name}_partner"] = (
                    analyze.correlation(values, other)
                )
            rows.append(row)
    return pd.DataFrame(rows)


def pack_of(packs):
    """{slug: request that asked the axis} for new, 033 and EXP-025 axes."""
    groups = {
        s: "exp025-core12" if s in CORE12_AXES else "exp025-addon" for s in analyze.WORK
    }
    for pack in "ab":
        schema = analyze.read_schema(
            analyze.EXP032 / f"features-movies-pilot-pack-{pack}/movies.json"
        )
        groups |= {q.split("_", 1)[1]: f"033-{pack}" for q in schema}
    for pack in packs["packs"]:
        groups |= {packs["features"][q]["slug"]: pack["pack"] for q in pack["features"]}
    return groups


def pack_summary(corr, new):
    """Mean |r| of new-axis pairs (n >= MIN_R_N) in the same request and in different requests."""
    pairs = corr[
        corr.axis_a.isin(new)
        & corr.axis_b.isin(new)
        & (corr.n_both >= MIN_R_N)
        & corr.r.notna()
    ]
    out = {}
    for side in SIDES:
        for name, same in (("same_pack", True), ("cross_pack", False)):
            r = pairs[(pairs.side == side) & (pairs.same_pack == same)].r.abs()
            out[f"{side}_{name}"] = {
                "pairs": len(r),
                "mean_abs_r": float(r.mean()) if len(r) else None,
            }
    return out


def correlations(dense, slugs):
    """All pairs of axes, same side, on reviews where both are stated."""
    values = {
        (s, side): stated_values(dense, c)
        for s in slugs
        for side, c in columns(s).items()
    }
    rows = []
    for i, a in enumerate(slugs):
        for b in slugs[i + 1 :]:
            for side in SIDES:
                n, r = analyze.correlation(values[a, side], values[b, side])
                rows.append(
                    {"axis_a": a, "axis_b": b, "side": side, "n_both": n, "r": r}
                )
    return pd.DataFrame(rows)


def supported_abs_r(corr, slug, others):
    """Testable correlations (n >= MIN_R_N) of one axis with a set of axes."""
    pair = corr[
        (
            ((corr.axis_a == slug) & corr.axis_b.isin(others))
            | ((corr.axis_b == slug) & corr.axis_a.isin(others))
        )
        & (corr.n_both >= MIN_R_N)
        & corr.r.notna()
    ]
    other = np.where(pair.axis_a == slug, pair.axis_b, pair.axis_a)
    return pair.assign(other=other, abs_r=pair.r.abs()).sort_values(
        "abs_r", ascending=False
    )


def redundancy(corr, slug, others):
    pair = supported_abs_r(corr, slug, others)
    if len(pair) and pair.abs_r.iloc[0] >= MAX_ABS_R:
        top = pair.iloc[0]
        return f"redundant with {top.other} ({top.side} r={top.r:.2f}, n={top.n_both})"
    return ""


def gates(row):
    """Pass or fail per gate; a missing value fails."""
    return {
        "gate_coverage": bool(
            row["work_coverage"] >= MIN_COVERAGE
            or row["preference_coverage"] >= MIN_COVERAGE
        ),
        "gate_signal": bool(
            row["work_item_icc"] >= MIN_WORK_ICC
            or row["preference_viewer_icc_lo"] > MIN_PREF_ICC_LO
        ),
        "gate_star": bool(
            row["work_star_eta2"] < MAX_STAR_ETA2
            and row["preference_star_eta2"] < MAX_STAR_ETA2
        ),
    }


def select(table, corr, accepted):
    """Apply the gates, then choose greedily by mean rank. table: one row per axis, indexed by slug.

    Only rows with role "candidate" can be selected; other rows keep their role as the decision.
    """
    table = table.copy()
    for slug, row in table.iterrows():
        for name, passed in gates(row).items():
            table.loc[slug, name] = passed
        others = [a for a in accepted if a != slug]
        pair = supported_abs_r(corr, slug, others)
        table.loc[slug, "max_abs_r_accepted"] = (
            pair.abs_r.max() if len(pair) else np.nan
        )
        table.loc[slug, "gate_redundant"] = not redundancy(corr, slug, others)
    table["mean_rank"] = np.nan
    table["decision"] = table.role
    table["reason"] = ""
    names = ["gate_coverage", "gate_signal", "gate_star", "gate_redundant"]
    candidate = table.role == "candidate"
    for slug in table.index[candidate]:
        failed = [n.removeprefix("gate_") for n in names[:3] if not table.loc[slug, n]]
        if not table.loc[slug, "gate_redundant"]:
            failed.append(redundancy(corr, slug, accepted))
        if failed:
            table.loc[slug, ["decision", "reason"]] = ["rejected", "; ".join(failed)]
    eligible = table[candidate & (table.decision == "candidate")]
    if eligible.empty:
        return table
    # Rank 1 is best; a missing value (also no testable correlation) ranks last.
    ranks = pd.concat(
        [
            eligible[c].astype(float).rank(ascending=ascending, na_option="bottom")
            for c, ascending in (
                ("preference_viewer_icc", False),
                ("work_item_icc", False),
                ("preference_coverage", False),
                ("max_abs_r_accepted", True),
            )
        ],
        axis=1,
    ).mean(axis=1)
    table.loc[ranks.index, "mean_rank"] = ranks
    chosen = []
    for slug in sorted(ranks.index, key=lambda s: (ranks[s], s)):
        reason = redundancy(corr, slug, [*accepted, *chosen])
        if reason:
            table.loc[slug, ["decision", "reason"]] = ["rejected", reason]
        elif len(chosen) >= TARGET_NEW_AXES:
            table.loc[slug, ["decision", "reason"]] = [
                "reserve",
                f"target of {TARGET_NEW_AXES} reached",
            ]
        else:
            chosen.append(slug)
            table.loc[slug, ["decision", "reason"]] = ["selected", "passes all gates"]
    return table


def load_labels(label_dir):
    """Annotator rows: one per (file, review)."""
    rows = []
    for path in sorted(label_dir.glob("*.json")):
        for label in json.loads(path.read_text(encoding="utf-8"))["labels"]:
            axes = {}
            for item in label["axes"]:
                if (
                    item["axis"] in axes
                    or item["work"] not in {"low", "mid", "high", "unknown"}
                    or item["preference"] not in {"low", "either", "high", "unknown"}
                ):
                    raise ValueError(
                        f"{path}/{label['review_id']}: invalid label {item}"
                    )
                axes[item["axis"]] = item
            rows.append((label["review_id"], axes))
    return rows


def score_class(value, side):
    if np.isnan(value):
        return "unknown"
    return (
        "low"
        if value < -CLASS_CUT
        else "high"
        if value > CLASS_CUT
        else "mid"
        if side == "work"
        else "either"
    )


def audit_table(frame, key, labels, canonical):
    """canonical: {canonical_id: slug} of the axes to score."""
    model = frame.set_index("review_id")
    pairs = []
    for opaque, axes in labels:
        if opaque not in key:
            raise ValueError(f"Unknown audit review id {opaque}")
        review = model.loc[[key[opaque]["review_id"]]]
        for axis, slug in canonical.items():
            for side, column in columns(slug).items():
                truth = axes.get(axis, {}).get(side, "unknown")
                pairs.append(
                    (
                        slug,
                        side,
                        truth,
                        score_class(stated_values(review, column).iloc[0], side),
                    )
                )
    pairs = pd.DataFrame(pairs, columns=["slug", "side", "truth", "model"])

    def summarize(part):
        silent = part[part.truth == "unknown"]
        spoken = part[part.truth != "unknown"]
        both = spoken[spoken.model != "unknown"]
        opposite = ((both.truth == "low") & (both.model == "high")) | (
            (both.truth == "high") & (both.model == "low")
        )
        row = {
            "n": len(part),
            "annotator_unknown": len(silent),
            "unsupported_rate": (silent.model != "unknown").mean(),
            "annotator_stated": len(spoken),
            "miss_rate": (spoken.model == "unknown").mean(),
            "both_stated": len(both),
            "direction_agreement": (both.truth == both.model).mean(),
            "opposite_rate": opposite.mean(),
        }
        flags = []
        if len(silent) >= FLAG_MIN_N and row["unsupported_rate"] > FLAG_UNSUPPORTED:
            flags.append("unsupported")
        if len(spoken) >= FLAG_MIN_N and row["miss_rate"] > FLAG_MISS:
            flags.append("miss")
        if len(both) >= FLAG_MIN_N and row["direction_agreement"] < FLAG_AGREEMENT:
            flags.append("direction")
        return row | {"flags": ";".join(flags)}

    rows = [
        {"slug": s, "side": d, **summarize(p)}
        for (s, d), p in pairs.groupby(["slug", "side"])
    ]
    rows += [
        {"slug": "ALL", "side": d, **summarize(p)} for d, p in pairs.groupby("side")
    ]
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/local/exp032-i2"))
    parser.add_argument("--old-root", type=Path, default=Path("data/local/exp033"))
    parser.add_argument(
        "--exp025",
        type=Path,
        default=Path("data/local/exp025-coldstart/reviews.parquet"),
    )
    parser.add_argument("--packs", type=Path, default=HERE)
    parser.add_argument("--artifacts", type=Path, default=HERE / "artifacts")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument(
        "--known", type=float, default=KNOWN, help="other than 0.5: post-hoc check"
    )
    parser.add_argument("--out-name", default="pilot")
    args = parser.parse_args()
    if args.known != 0.5 and args.out_name == "pilot":
        parser.error("a post-hoc --known needs its own --out-name")
    globals()["KNOWN"] = args.known

    packs = json.loads((args.artifacts / "packs_manifest.json").read_text())
    manifest = analyze.read_manifest(args.root / "manifest.tsv")
    ids = set(manifest.review_id)
    frame, inputs = manifest, {}
    for pack in packs["packs"]:
        name = pack["pack"].removeprefix("features-")
        schema = args.packs / pack["pack"] / "movies.json"
        if analyze.sha256(schema) != pack["sha256"]:
            raise ValueError(f"{schema} differs from packs_manifest.json")
        values, inputs[name] = load_answers(
            args.root,
            manifest,
            args.root / "out" / name,
            schema,
            args.model,
            args.dataset,
        )
        frame = frame.join(values, on="review_id", validate="1:1")
    old_manifest = analyze.read_manifest(args.old_root / "manifest.tsv")
    for pack, recipe in RECIPES_033.items():
        schema = analyze.EXP032 / f"features-movies-pilot-pack-{pack}/movies.json"
        values, inputs[f"033-{pack}"] = load_answers(
            args.old_root,
            old_manifest,
            args.old_root / pack / "out",
            schema,
            args.model,
            args.dataset,
            ids,
            recipe,
        )
        frame = frame.join(values, on="review_id", validate="1:1")
    frame = add_exp025(frame, args.exp025)
    dense, short = frame[frame.cohort == "dense"], frame[frame.cohort == "short"]

    new = {f["slug"]: f["canonical_id"] for f in packs["features"].values()}
    with (HERE.parent.parent / "candidates.csv").open(encoding="utf-8") as stream:
        registry = {
            r["jev_slug"]: r["canonical_id"]
            for r in csv.DictReader(stream)
            if r["jev_slug"]
        }
    ten = KEEP_033 + DEFER_033 + DROP_033
    accepted = [*analyze.WORK, *KEEP_033]
    roles = dict.fromkeys(KEEP_033, "accepted_033") | dict.fromkeys(
        DROP_033, "dropped_033"
    )
    roles |= dict.fromkeys(DEFER_033, "reported_v1")
    table = pd.DataFrame.from_dict(
        {
            slug: {
                "canonical_id": new.get(slug) or registry[slug],
                "source": "new" if slug in new else "033",
                "role": roles.get(slug, "candidate"),
                **axis_metrics(dense, short, slug),
            }
            for slug in [*new, *ten]
        },
        orient="index",
    ).rename_axis("slug")
    corr = correlations(dense, [*analyze.WORK, *ten, *new])
    table = select(table, corr, accepted)
    within = pd.DataFrame.from_dict(
        {s: star_group_metrics(dense, s) for s in new}, orient="index"
    )
    table = table.join(within)
    groups = pack_of(packs)
    corr["same_pack"] = corr.axis_a.map(groups) == corr.axis_b.map(groups)
    by_pack = pack_summary(corr, new)
    for name, value in by_pack.items():
        print(
            f"new axes, {name}: {value['pairs']} pairs, mean |r| {value['mean_abs_r']}"
        )

    out = args.artifacts / args.out_name
    out.mkdir(parents=True, exist_ok=True)
    label_dir = args.artifacts / "audit_labels"
    labels = load_labels(label_dir)
    if labels:
        key = json.loads((args.artifacts / "audit_key.json").read_text())
        # New axes come last: a repeated axis is scored with its v2 answers.
        known = {c: s for s, c in [*((s, registry[s]) for s in ten), *new.items()]}
        seen = {axis for _, axes in labels for axis in axes}
        if seen - known.keys():
            raise ValueError(
                f"Audit labels name unknown axes: {sorted(seen - known.keys())}"
            )
        scored = {c: s for c, s in known.items() if s in new or c in seen}
        audit = audit_table(frame, key, labels, scored)
        audit.to_csv(out / "audit.csv", index=False, float_format="%.6g")
        for side in SIDES:
            part = audit[audit.side == side].set_index("slug")
            for col in (
                "unsupported_rate",
                "miss_rate",
                "direction_agreement",
                "flags",
            ):
                table[f"audit_{side}_{col}"] = table.index.map(part[col])
    else:
        print(f"No audit labels in {label_dir}; audit skipped")

    table.to_csv(out / "axes.csv", float_format="%.6g")
    corr.to_csv(out / "correlations.csv", index=False, float_format="%.6g")
    repeated = compare_repeated(dense, new)
    repeated.to_csv(out / "repeated.csv", index=False, float_format="%.6g")
    missing = sorted(v2 for v2, _ in REPEATED.values() if v2 not in new)
    if missing:
        print(f"WARNING: repeated axes not in the packs: {missing}", file=sys.stderr)
    selected = table[table.decision == "selected"].sort_values(
        "mean_rank", kind="stable"
    )
    selected.to_csv(out / "selected.csv", float_format="%.6g")
    provenance = {
        "argv": [sys.executable, *sys.argv],
        "seed": analyze.SEED,
        "new_axes_mean_abs_r_by_pack": by_pack,
        "gates": {
            k: globals()[k]
            for k in (
                "KNOWN",
                "MIN_COVERAGE",
                "MIN_WORK_ICC",
                "MIN_PREF_ICC_LO",
                "MAX_STAR_ETA2",
                "MAX_ABS_R",
                "MIN_R_N",
                "TARGET_NEW_AXES",
            )
        },
        "script_sha256": analyze.sha256(Path(__file__)),
        "analyze033_sha256": analyze.sha256(EXP033 / "analyze.py"),
        "manifest_sha256": analyze.sha256(args.root / "manifest.tsv"),
        "exp025_sha256": analyze.sha256(args.exp025),
        "packs_manifest_sha256": analyze.sha256(args.artifacts / "packs_manifest.json"),
        "audit_label_sha256": {
            p.name: analyze.sha256(p) for p in sorted(label_dir.glob("*.json"))
        },
        "reviews": {
            "dense": len(dense),
            "short": len(short),
            "exp025_matched_dense": int(dense.known_work_pace.notna().sum()),
        },
        "answers": inputs,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"{len(selected)} axes selected (target {TARGET_NEW_AXES}); wrote {out}")


if __name__ == "__main__":
    main()
