"""Draw a uniform random review sample per domain and build user-feature requests.

Reuses the exact evidence policy and questions of the reviewed case requests
(`review-case20-v1`). Review title and text are copied unchanged; rating, helpful votes,
verified flag and images are excluded. Writes the request JSONL and
`results/review-lengths.json` with per-domain review counts and text lengths.

Usage: python make_review_sample.py --per-domain 50 --seed 15 --out PATH
"""

import argparse
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = HERE.parent / "artifacts/clef-case-study-20261208"
SOURCE = CASE / "review-selection/sources/cross_domain_users_sampled.jsonl.gz"
SOURCE_SHA256 = "8edebfecbd7e05e6461c6dfd86296419eca7e1119c1b534985097b7d0bad390a"
DOMAINS = {
    "Books": "books",
    "Electronics": "electronics",
    "Home_and_Kitchen": "home",
    "Beauty_and_Personal_Care": "personal_care",
}


def quantile(values, q):
    return values[min(len(values) - 1, int(q * len(values)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-domain", type=int, default=50)
    ap.add_argument("--seed", type=int, default=15)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise SystemExit("source SHA256 mismatch")

    template = None
    case_ids = set()
    for line in (CASE / "review-requests.jsonl").read_text().splitlines():
        case = json.loads(line)
        case_ids.add(case["review_id"])
        template = template or case["request"]

    pool = defaultdict(list)  # domain -> [(review_id, title, text)]
    users = defaultdict(set)
    empty = defaultdict(int)
    with gzip.open(SOURCE, "rt") as f:
        for line in f:
            user = json.loads(line)
            for source_domain, reviews in user["interactions"].items():
                domain = DOMAINS[source_domain]
                for index, r in enumerate(reviews):
                    review_id = f"{user['user_id']}:{source_domain}:{index}"
                    if not (r.get("text") or "").strip():
                        empty[domain] += 1
                        continue
                    users[domain].add(user["user_id"])
                    if review_id not in case_ids:
                        pool[domain].append((review_id, r.get("title") or "", r["text"]))

    rng = random.Random(args.seed)
    stats, out = {}, []
    for domain in sorted(pool):
        lengths = sorted(len((t + x).encode()) for _, t, x in pool[domain])
        stats[domain] = {
            "reviews_with_text": len(pool[domain]),
            "empty_text_reviews": empty[domain],
            "users": len(users[domain]),
            "text_bytes_mean": round(sum(lengths) / len(lengths)),
            "text_bytes_p50": quantile(lengths, 0.5),
            "text_bytes_p90": quantile(lengths, 0.9),
            "text_bytes_p99": quantile(lengths, 0.99),
            "share_over_20kb": round(sum(x > 20_000 for x in lengths) / len(lengths), 4),
        }
        for n, (review_id, title, text) in enumerate(rng.sample(pool[domain], args.per_domain)):
            request = {
                "state": {
                    "evidence_policy": template["state"]["evidence_policy"],
                    "review_title": title,
                    "review_text": text,
                },
                "questions": template["questions"],
            }
            out.append(
                {
                    "case_id": f"s2-{domain}-{n:02d}",
                    "domain": domain,
                    "review_id": review_id,
                    "request": request,
                }
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/review-lengths.json").write_text(
        json.dumps(
            {
                "source_sha256": SOURCE_SHA256,
                "sample": {
                    "path": args.out.name,
                    "sha256": sha,
                    "per_domain": args.per_domain,
                    "seed": args.seed,
                    "excluded_case_reviews": sorted(case_ids),
                },
                "domains": stats,
            },
            indent=1,
        )
    )
    print(json.dumps(stats, indent=1), sha)


if __name__ == "__main__":
    main()
