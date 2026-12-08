"""Draw a uniform random product sample per domain and record catalog length stats.

Input is the pinned MemoryCD product JSONL (see artifacts/memorycd-products-20261207).
Rows are copied byte-for-byte. Writes the sample JSONL and `results/catalog-lengths.json`.

Usage: python make_sample.py --per-domain 50 --seed 15 --out PATH
"""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CATALOG = EXP / "artifacts/memorycd-products-20261207/products.jsonl"
CATALOG_SHA256 = "9014d7663dacff9a31e30bab36f3710ec8ed1355e857c7d17a4ea5bd0ef8ad3a"
# Products already used in the matched case study.
EXCLUDE = {
    "0545425573",
    "B0BSQL7M51",
    "B08G1QHY8K",
    "B0C4CPL2RV",
    "1643523317",
    "B08GFTPQ5B",
    "B08G11HJ7T",
    "B07793C75L",
    "0385529813",
}


def quantile(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, int(q * len(sorted_values)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-domain", type=int, default=50)
    ap.add_argument("--seed", type=int, default=15)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    digest = hashlib.sha256()
    rows = defaultdict(list)  # domain -> [(line, metadata_bytes, id)]
    with CATALOG.open("rb") as f:
        for line in f:
            digest.update(line)
            row = json.loads(line)
            meta = json.dumps(row["metadata"], ensure_ascii=False, separators=(",", ":"))
            rows[row["domain"]].append((line, len(meta.encode()), row["metadata"]["parent_asin"]))
    if digest.hexdigest() != CATALOG_SHA256:
        raise SystemExit("catalog SHA256 mismatch")

    rng = random.Random(args.seed)
    sample, stats = [], {}
    for domain in sorted(rows):
        pool = [r for r in rows[domain] if r[2] not in EXCLUDE]
        sample += rng.sample(pool, args.per_domain)
        lengths = sorted(r[1] for r in rows[domain])
        stats[domain] = {
            "products": len(lengths),
            "metadata_bytes_mean": round(sum(lengths) / len(lengths)),
            "metadata_bytes_p50": quantile(lengths, 0.5),
            "metadata_bytes_p90": quantile(lengths, 0.9),
            "metadata_bytes_p99": quantile(lengths, 0.99),
            "share_over_bytes": {
                str(t): round(sum(x > t for x in lengths) / len(lengths), 4)
                for t in (8_000, 12_000, 16_000, 24_000)
            },
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        for line, _, _ in sample:
            f.write(line)
    out_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/catalog-lengths.json").write_text(
        json.dumps(
            {
                "catalog_sha256": CATALOG_SHA256,
                "sample": {
                    "path": args.out.name,
                    "sha256": out_sha,
                    "per_domain": args.per_domain,
                    "seed": args.seed,
                    "excluded_case_products": sorted(EXCLUDE),
                },
                "domains": stats,
            },
            indent=1,
        )
    )
    print(json.dumps(stats, indent=1), out_sha)


if __name__ == "__main__":
    main()
