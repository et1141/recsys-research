"""Compare CLEF-Flash-9B and CLEF-27B user features on random review sample 2.

Reads saved `cases` outputs (no inference). Reports throughput per domain with a time
estimate for all reviews, agreement, missingness, demographic inference rate, and
within-domain variation of value fields. Writes a blinded set of disagreement cells.

Usage: python compare_reviews2.py --run-dir PATH
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent
MISSING = ("unknown", "not_applicable")
DEGREE = {"none": 0, "low": 1, "moderate": 2, "high": 3}
MODELS = ("flash", "27b")


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load(run, model):
    dirs = sorted(run.glob(f"{model}-job-*"))
    if len(dirs) != 1:
        raise SystemExit(f"expected one {model} job dir, found {dirs}")
    out = dirs[0]
    results = {r["case_id"]: r for r in read_jsonl(out / "cases.results.jsonl")}
    errors = read_jsonl(out / "cases.errors.jsonl")
    runtime = json.loads((out / "runtime.json").read_text())
    return {"dir": out.name, "results": results, "errors": errors, "startup": runtime.get("startup_seconds")}


def eta_squared(values_by_domain):
    allv = [v for vs in values_by_domain.values() for v in vs]
    if len(allv) < 2 or pstdev(allv) == 0:
        return None
    grand = mean(allv)
    between = sum(len(vs) * (mean(vs) - grand) ** 2 for vs in values_by_domain.values() if vs)
    return between / sum((v - grand) ** 2 for v in allv)


def expected_degree(answer):
    p = answer["probabilities"]
    return sum(p.get(k, 0) * v for k, v in DEGREE.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--lengths", type=Path, default=HERE / "results/review-lengths.json")
    args = ap.parse_args()
    lengths = json.loads(args.lengths.read_text())["domains"]
    data = {m: load(args.run_dir, m) for m in MODELS}
    common = sorted(set(data["flash"]["results"]) & set(data["27b"]["results"]))
    domain = {c: data["27b"]["results"][c]["domain"] for c in common}
    fields = sorted(data["27b"]["results"][common[0]]["response"]["answers"])
    values = [f for f in fields if set(data["27b"]["results"][common[0]]["response"]["answers"][f]["probabilities"]) >= set(DEGREE)]
    out = {"models": {}, "domains": {}, "fields": {}}

    for m, d in data.items():
        out["models"][m] = {
            "job_dir": d["dir"],
            "succeeded": len(d["results"]),
            "errors": len(d["errors"]),
            "startup_seconds": round(d["startup"] or 0, 1),
        }
    for dom, st in sorted(lengths.items()):
        row = {"sample": sum(1 for c in common if domain[c] == dom), "reviews": st["reviews_with_text"]}
        for m, d in data.items():
            secs = [r["wall_seconds"] for r in d["results"].values() if r["domain"] == dom]
            mu = mean(secs)
            row[m] = {
                "sec_per_review_mean": round(mu, 2),
                "sec_per_review_se": round(pstdev(secs) / len(secs) ** 0.5, 3),
                "all_reviews_gpu_hours_1gpu": round(st["reviews_with_text"] * mu / 3600, 1),
                "all_reviews_wall_hours_2gpu": round(st["reviews_with_text"] * mu / 3600 / 2, 1),
            }
        out["domains"][dom] = row

    for f in fields:
        exact = miss_agree = within1 = both_present = 0
        miss = {m: 0 for m in MODELS}
        na = {m: 0 for m in MODELS}
        by_dom = {m: defaultdict(list) for m in MODELS}
        for c in common:
            a = {m: data[m]["results"][c]["response"]["answers"][f] for m in MODELS}
            ca, cb = a["flash"]["choice"], a["27b"]["choice"]
            exact += ca == cb
            miss_agree += (ca in MISSING) == (cb in MISSING)
            if f in values and ca in DEGREE and cb in DEGREE:
                both_present += 1
                within1 += abs(DEGREE[ca] - DEGREE[cb]) <= 1
            for m in MODELS:
                miss[m] += a[m]["choice"] in MISSING
                na[m] += a[m]["choice"] == "not_applicable"
                if f in values:
                    by_dom[m][domain[c]].append(expected_degree(a[m]))
        n = len(common)
        out["fields"][f] = {
            "exact_agreement": round(exact / n, 3),
            "missing_status_agreement": round(miss_agree / n, 3),
            "within_one_if_both_present": round(within1 / both_present, 3) if both_present else None,
            "both_present": both_present,
            "missing_rate": {m: round(miss[m] / n, 3) for m in MODELS},
            "na_rate": {m: round(na[m] / n, 3) for m in MODELS},
            "domain_eta2": {
                m: (round(e, 3) if (e := eta_squared(by_dom[m])) is not None else None) for m in MODELS
            }
            if f in values
            else None,
        }

    rng = random.Random(15)
    cells = [
        (c, f)
        for c in common
        for f in fields
        if data["flash"]["results"][c]["response"]["answers"][f]["choice"]
        != data["27b"]["results"][c]["response"]["answers"][f]["choice"]
    ]
    rng.shuffle(cells)
    blind, key = [], []
    for n, (c, f) in enumerate(cells[:60]):
        pair = list(MODELS)
        rng.shuffle(pair)
        blind.append(
            {
                "cell": n,
                "case_id": c,
                "domain": domain[c],
                "field": f,
                "A": data[pair[0]]["results"][c]["response"]["answers"][f]["choice"],
                "B": data[pair[1]]["results"][c]["response"]["answers"][f]["choice"],
            }
        )
        key.append({"cell": n, "A": pair[0], "B": pair[1]})
    out["disagreement_cells_total"] = len(cells)
    out["cells_total"] = len(common) * len(fields)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/reviews2-comparison.json").write_text(json.dumps(out, indent=1))
    (HERE / "results/reviews2-blind-cells.json").write_text(json.dumps(blind, indent=1))
    (HERE / "results/reviews2-blind-key.json").write_text(json.dumps(key, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "fields"}, indent=1))
    print(f"\n{'field':32s} exact missAgr within1 | miss flash/27b | NA flash/27b | eta2 flash/27b")
    for f, r in out["fields"].items():
        e = r["domain_eta2"] or {"flash": "-", "27b": "-"}
        print(
            f"{f:32s} {r['exact_agreement']:.2f}  {r['missing_status_agreement']:.2f}  {r['within_one_if_both_present']} | "
            f"{r['missing_rate']['flash']:.2f}/{r['missing_rate']['27b']:.2f} | {r['na_rate']['flash']:.2f}/{r['na_rate']['27b']:.2f} | "
            f"{e['flash']}/{e['27b']}"
        )


if __name__ == "__main__":
    main()
