"""Compare Open-Jev-9B, CLEF-27B and CLEF-Flash-9B on the exp015 matched case study.

Reads saved raw outputs only (no inference). Scores predeclared sentinels, pairwise
agreement, unknown/not_applicable mass, confidence and latency. Writes
`results/case-comparison.json` and prints a Markdown summary.

Usage: python compare_cases.py [--artifacts PATH]
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
MISSING = ("unknown", "not_applicable")
MODELS = ("openjev9b", "clef27b", "flash9b")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def strip_model(request):
    req = dict(request)
    req.pop("model", None)
    return hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()


def load(art):
    case = art / "clef-case-study-20261208"
    job = case / "runner" / "job-20480"
    out = {m: {} for m in MODELS}  # model -> case_id -> {"answers", "seconds", "req"}
    for row in read_jsonl(
        art / "openjev9b-twelve-quality-isolated-20261207" / "requests-responses.jsonl"
    ):
        out["openjev9b"]["product:" + row["product_id"]] = row
    for row in read_jsonl(
        case / "openjev-review-reference" / "results" / "cases.results.jsonl"
    ):
        out["openjev9b"][row["case_id"]] = row
    for model, sub in (("clef27b", "27b"), ("flash9b", "flash")):
        for row in read_jsonl(job / sub / "cases.results.jsonl"):
            out[model][row["case_id"]] = row
    return {
        m: {
            cid: {
                "answers": r["response"]["answers"],
                "seconds": r["wall_seconds"],
                "req": strip_model(r["request"]),
            }
            for cid, r in rows.items()
        }
        for m, rows in out.items()
    }, case


def sentinels(case):
    items = []
    for name, track in (
        ("product-sentinels.json", "product"),
        ("review-value-sentinels.json", "review_value_bigfive"),
        ("review-quasi-sentinels.json", "review_quasi"),
    ):
        for s in json.loads((case / name).read_text())["sentinels"]:
            cid = "product:" + s["product_id"] if "product_id" in s else s["case_id"]
            items.append(
                {
                    "track": track,
                    "case_id": cid,
                    "feature": s["feature_id"],
                    "accepted": s["accepted_labels"],
                }
            )
    return items


def entropy(p):
    return -sum(v * math.log(v) for v in p.values() if v > 0) / math.log(len(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=EXP / "artifacts")
    args = ap.parse_args()
    data, case = load(args.artifacts)
    cases = sorted(data["clef27b"])
    assert all(set(data[m]) == set(cases) for m in MODELS), "case sets differ"

    # Request identity apart from the model selector.
    identity = {cid: len({data[m][cid]["req"] for m in MODELS}) == 1 for cid in cases}

    # Sentinel scoring: argmax hit and probability mass on accepted labels.
    sent = sentinels(case)
    sent_rows, sent_sum = [], defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, 0]))
    for s in sent:
        # Split: "abstain" sentinels expect unknown only; "detect" sentinels expect a degree/value.
        s["kind"] = "abstain" if s["accepted"] == ["unknown"] else "detect"
        row = dict(s)
        for m in MODELS:
            a = data[m][s["case_id"]]["answers"][s["feature"]]
            hit = a["choice"] in s["accepted"]
            mass = sum(a["probabilities"].get(k, 0.0) for k in s["accepted"])
            # Lenient: an "unknown"-only sentinel also accepts not_applicable (both are missing, not degree).
            lenient = hit or (
                s["accepted"] == ["unknown"] and a["choice"] == "not_applicable"
            )
            row[m] = {
                "choice": a["choice"],
                "p_choice": round(a["probabilities"][a["choice"]], 3),
                "hit": hit,
                "lenient_hit": lenient,
                "mass": round(mass, 3),
            }
            keys = [s["track"], f"{s['track']}/{s['kind']}"]
            # Cluster checks: review-03 holds 14/23 value sentinels; ease_of_use holds 4/15 product sentinels.
            if s["track"] == "review_value_bigfive" and s["case_id"] != "review-03":
                keys.append("review_value_bigfive/without-review-03")
            if s["track"] == "product" and s["feature"] != "ease_of_use":
                keys.append("product/without-ease_of_use")
            for key in keys:
                acc = sent_sum[key][m]
                acc[0] += hit
                acc[1] += 1
                acc[2] += mass
                acc[3] += lenient
        sent_rows.append(row)

    # Per-track cell statistics.
    stats = {}
    for track, pref in (("product", "product:"), ("review", "review-")):
        tcases = [c for c in cases if c.startswith(pref)]
        feats = sorted(data["clef27b"][tcases[0]]["answers"])
        cells = [(c, f) for c in tcases for f in feats]
        st = {
            "cells": len(cells),
            "per_model": {},
            "agreement": {},
            "per_feature_missing": {},
        }
        for m in MODELS:
            ans = [data[m][c]["answers"][f] for c, f in cells]
            st["per_model"][m] = {
                "mean_top_prob": round(
                    mean(max(a["probabilities"].values()) for a in ans), 3
                ),
                "mean_norm_entropy": round(
                    mean(entropy(a["probabilities"]) for a in ans), 3
                ),
                "argmax_unknown_or_na": sum(a["choice"] in MISSING for a in ans),
                "mean_unknown_na_mass": round(
                    mean(
                        sum(a["probabilities"].get(k, 0) for k in MISSING) for a in ans
                    ),
                    3,
                ),
                "request_seconds_mean": round(
                    mean(data[m][c]["seconds"] for c in tcases), 2
                ),
                "request_seconds_median": round(
                    median(data[m][c]["seconds"] for c in tcases), 2
                ),
            }
        for a, b in combinations(MODELS, 2):
            same = sum(
                data[a][c]["answers"][f]["choice"] == data[b][c]["answers"][f]["choice"]
                for c, f in cells
            )
            st["agreement"][f"{a}~{b}"] = same
        for f in feats:
            st["per_feature_missing"][f] = {
                m: round(
                    mean(
                        sum(
                            data[m][c]["answers"][f]["probabilities"].get(k, 0)
                            for k in MISSING
                        )
                        for c in tcases
                    ),
                    2,
                )
                for m in MODELS
            }
        st["argmax_table"] = {
            c: {f: [data[m][c]["answers"][f]["choice"] for m in MODELS] for f in feats}
            for c in tcases
        }
        stats[track] = st

    result = {
        "models": MODELS,
        "request_identity_all_cases": all(identity.values()),
        "request_identity_failures": [c for c, ok in identity.items() if not ok],
        "sentinel_summary": {
            t: {
                m: {
                    "argmax_hits": v[0],
                    "lenient_hits": v[3],
                    "n": v[1],
                    "mean_mass": round(v[2] / v[1], 3),
                }
                for m, v in d.items()
            }
            for t, d in sent_sum.items()
        },
        "sentinels": sent_rows,
        "tracks": stats,
    }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "case-comparison.json").write_text(json.dumps(result, indent=1))

    print(
        "request identity (minus model):",
        result["request_identity_all_cases"],
        result["request_identity_failures"],
    )
    print("\n| track | " + " | ".join(MODELS) + " |\n|---|---|---|---|")
    for t, d in result["sentinel_summary"].items():
        print(
            f"| {t} | "
            + " | ".join(
                f"{d[m]['argmax_hits']}/{d[m]['n']} (lenient {d[m]['lenient_hits']}, mass {d[m]['mean_mass']})"
                for m in MODELS
            )
            + " |"
        )
    for t, st in stats.items():
        print(f"\n## {t} ({st['cells']} cells)")
        for m, v in st["per_model"].items():
            print(m, v)
        print("agreement", st["agreement"])
        print("unknown+N/A mass per feature (oj, 27b, flash):")
        for f, v in st["per_feature_missing"].items():
            print(f"  {f:32s}", v["openjev9b"], v["clef27b"], v["flash9b"])
    print("\n## sentinel misses: model -> (choice, p(choice), mass on accepted labels)")
    for r in sent_rows:
        if not all(r[m]["hit"] for m in MODELS):
            print(
                r["track"],
                r["case_id"],
                r["feature"],
                r["accepted"],
                {m: (r[m]["choice"], r[m]["p_choice"], r[m]["mass"]) for m in MODELS},
            )


if __name__ == "__main__":
    main()
