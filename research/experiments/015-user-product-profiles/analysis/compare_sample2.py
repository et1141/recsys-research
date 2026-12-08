"""Compare CLEF-Flash-9B and CLEF-27B product features on random sample 2.

Reads saved product_job outputs (no inference). Reports coverage, context overflows,
per-domain throughput and catalog time estimates, agreement, missingness, and how much
of each feature's variation is explained by domain alone. Also writes a blinded set of
disagreement cells for manual adjudication.

Usage: python compare_sample2.py --run-dir PATH
"""

import argparse
import json
import random
from collections import Counter, defaultdict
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


def job_dir(run, model):
    dirs = sorted(run.glob(f"{model}-job-*"))
    if len(dirs) != 1:
        raise SystemExit(f"expected one {model} job dir, found {dirs}")
    return dirs[0]


def stem(out):
    files = sorted(out.glob("*.results.jsonl"))
    if len(files) != 1:
        raise SystemExit(f"expected one results file in {out}")
    return files[0].name.removesuffix(".results.jsonl")


def load(run, model):
    out = job_dir(run, model)
    s = stem(out)
    results = {r["product_id"]: r for r in read_jsonl(out / f"{s}.results.jsonl")}
    errors = read_jsonl(out / f"{s}.errors.jsonl")
    attempts = [a for a in read_jsonl(out / f"{s}.attempts.jsonl") if a["event"] == "request"]
    # Throughput: time from one request start to the next (includes writes and failures).
    seconds = {}
    for a, b in zip(attempts, attempts[1:]):
        seconds[a["product_id"]] = b["timestamp"] - a["timestamp"]
    summary = read_jsonl(out / f"{s}.summaries.jsonl")
    runtime = json.loads((out / "runtime.json").read_text())
    job = json.loads((out / "job-summary.json").read_text()) if (out / "job-summary.json").exists() else {}
    return {
        "dir": out.name,
        "results": results,
        "errors": errors,
        "seconds": seconds,
        "summary": summary[-1] if summary else None,
        "startup_seconds": runtime.get("startup_seconds"),
        "job": job,
    }


def degree_score(answer):
    """Conditional expected degree (0..3) given the cell is not missing, and missing mass."""
    p = answer["probabilities"]
    present = sum(p[k] for k in DEGREE)
    score = sum(p[k] * v for k, v in DEGREE.items()) / present if present > 0 else None
    return score, 1 - present


def eta_squared(values_by_domain):
    """Share of variance of a feature explained by domain membership."""
    allv = [v for vs in values_by_domain.values() for v in vs]
    if len(allv) < 2 or pstdev(allv) == 0:
        return None
    grand = mean(allv)
    between = sum(len(vs) * (mean(vs) - grand) ** 2 for vs in values_by_domain.values() if vs)
    total = sum((v - grand) ** 2 for v in allv)
    return between / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--lengths", type=Path, default=HERE / "results/catalog-lengths.json")
    args = ap.parse_args()
    catalog = json.loads(args.lengths.read_text())["domains"]
    sample = {}
    for line in args.sample.read_text().split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        sample[row["metadata"]["parent_asin"]] = row
    data = {m: load(args.run_dir, m) for m in MODELS}
    out = {"models": {}, "domains": {}, "features": {}}

    for m, d in data.items():
        err_dom = Counter(e.get("domain") for e in d["errors"])
        out["models"][m] = {
            "job_dir": d["dir"],
            "succeeded": len(d["results"]),
            "errors": len(d["errors"]),
            "errors_by_domain": dict(err_dom),
            "startup_seconds": round(d["startup_seconds"] or 0, 1),
            "status": (d["summary"] or {}).get("status"),
        }

    # Throughput and catalog estimate per domain.
    for dom in sorted(catalog):
        ids = [i for i, r in sample.items() if r["domain"] == dom]
        row = {"sample": len(ids), "catalog_products": catalog[dom]["products"]}
        for m, d in data.items():
            secs = [d["seconds"][i] for i in ids if i in d["seconds"] and i in d["results"]]
            fail = sum(1 for i in ids if i not in d["results"])
            mu = mean(secs) if secs else None
            se = pstdev(secs) / len(secs) ** 0.5 if len(secs) > 1 else None
            n = catalog[dom]["products"]
            row[m] = {
                "ok": len(secs),
                "failed": fail,
                "sec_per_product_mean": round(mu, 2) if mu else None,
                "sec_per_product_se": round(se, 2) if se else None,
                "catalog_gpu_hours_1gpu": round(n * mu / 3600, 1) if mu else None,
                "catalog_wall_hours_2gpu": round(n * mu / 3600 / 2, 1) if mu else None,
                "expected_overflow_products": round(n * fail / len(ids)) if ids else None,
            }
        out["domains"][dom] = row

    # Feature agreement, missingness, and domain dependence.
    common = sorted(set(data["flash"]["results"]) & set(data["27b"]["results"]))
    feats = sorted(next(iter(data["27b"]["results"].values()))["response"]["answers"])
    for f in feats:
        rec = {"n": len(common)}
        exact = within1 = both_missing = miss_agree = 0
        scores = {m: defaultdict(list) for m in MODELS}
        missing_rate = {m: 0 for m in MODELS}
        na_rate = {m: 0 for m in MODELS}
        paired = []
        for i in common:
            dom = sample[i]["domain"]
            a = {m: data[m]["results"][i]["response"]["answers"][f] for m in MODELS}
            ca, cb = a["flash"]["choice"], a["27b"]["choice"]
            exact += ca == cb
            ma, mb = ca in MISSING, cb in MISSING
            miss_agree += ma == mb
            both_missing += ma and mb
            if not ma and not mb:
                within1 += abs(DEGREE[ca] - DEGREE[cb]) <= 1
            for m in MODELS:
                missing_rate[m] += a[m]["choice"] in MISSING
                na_rate[m] += a[m]["choice"] == "not_applicable"
                s, miss = degree_score(a[m])
                # Expected degree with missing cells as 0 contribution: what a ranker would use.
                scores[m][dom].append((s or 0) * (1 - miss))
            paired.append((scores["flash"][dom][-1], scores["27b"][dom][-1]))
        both_present = len(common) - sum(
            1
            for i in common
            if data["flash"]["results"][i]["response"]["answers"][f]["choice"] in MISSING
            or data["27b"]["results"][i]["response"]["answers"][f]["choice"] in MISSING
        )
        rec.update(
            exact_agreement=round(exact / len(common), 3),
            missing_status_agreement=round(miss_agree / len(common), 3),
            both_present=both_present,
            within_one_level_if_both_present=round(within1 / both_present, 3) if both_present else None,
            missing_rate={m: round(missing_rate[m] / len(common), 3) for m in MODELS},
            na_rate={m: round(na_rate[m] / len(common), 3) for m in MODELS},
            domain_eta2={m: (round(e, 3) if (e := eta_squared(scores[m])) is not None else None) for m in MODELS},
            pearson_flash_27b=round(pearson(paired), 3) if pearson(paired) is not None else None,
        )
        out["features"][f] = rec

    # Blinded disagreement set: random cells where argmax differs; order of A/B randomized.
    rng = random.Random(15)
    cells = [
        (i, f)
        for i in common
        for f in feats
        if data["flash"]["results"][i]["response"]["answers"][f]["choice"]
        != data["27b"]["results"][i]["response"]["answers"][f]["choice"]
    ]
    rng.shuffle(cells)
    blind, key = [], []
    for n, (i, f) in enumerate(cells[:60]):
        pair = [("flash", data["flash"]), ("27b", data["27b"])]
        rng.shuffle(pair)
        blind.append(
            {
                "cell": n,
                "product_id": i,
                "domain": sample[i]["domain"],
                "feature": f,
                "A": pair[0][1]["results"][i]["response"]["answers"][f]["choice"],
                "B": pair[1][1]["results"][i]["response"]["answers"][f]["choice"],
            }
        )
        key.append({"cell": n, "A": pair[0][0], "B": pair[1][0]})
    out["disagreement_cells_total"] = len(cells)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/sample2-comparison.json").write_text(json.dumps(out, indent=1))
    (HERE / "results/sample2-blind-cells.json").write_text(json.dumps(blind, indent=1))
    (HERE / "results/sample2-blind-key.json").write_text(json.dumps(key, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "features"}, indent=1))
    print(f"\n{'feature':30s} exact miss_agr within1 | miss% flash/27b | NA% flash/27b | eta2 flash/27b | r")
    for f, r in out["features"].items():
        print(
            f"{f:30s} {r['exact_agreement']:.2f}  {r['missing_status_agreement']:.2f}  "
            f"{r['within_one_level_if_both_present']} | {r['missing_rate']['flash']:.2f}/{r['missing_rate']['27b']:.2f} | "
            f"{r['na_rate']['flash']:.2f}/{r['na_rate']['27b']:.2f} | {r['domain_eta2']['flash']}/{r['domain_eta2']['27b']} | "
            f"{r['pearson_flash_27b']}"
        )


def pearson(pairs):
    if len(pairs) < 3:
        return None
    xs, ys = zip(*pairs)
    sx, sy = pstdev(xs), pstdev(ys)
    if sx == 0 or sy == 0:
        return None
    mx, my = mean(xs), mean(ys)
    return mean((x - mx) * (y - my) for x, y in pairs) / (sx * sy)


if __name__ == "__main__":
    main()
