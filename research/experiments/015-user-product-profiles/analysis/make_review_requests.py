"""Build user-feature requests for all reviews of selected domains, split into parts.

Same evidence policy and questions as the reviewed case requests (`review-case20-v1`).
Title and text are copied unchanged; rating, votes, verified flag and images are
excluded. Every review with nonblank text is included; training-only filtering is
applied downstream. Parts are assigned round-robin so each holds a similar mix.

Usage: python make_review_requests.py --domains books --parts 2 --out-dir DIR
"""

import argparse
import gzip
import hashlib
import json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", required=True, help="comma-separated, e.g. books")
    ap.add_argument("--parts", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--split",
        action="store_true",
        help="one request per question group (values, traits+style, demographics)",
    )
    args = ap.parse_args()
    wanted = set(args.domains.split(","))
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise SystemExit("source SHA256 mismatch")
    template = json.loads((CASE / "review-requests.jsonl").read_text().split("\n")[0])["request"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = "-".join(sorted(wanted)) + ("-split" if args.split else "")
    questions = template["questions"]
    groups = {"all": list(questions)}
    if args.split:
        demographics = [q for q in questions if q.startswith("author_")]
        traits = [q for q in questions if q.startswith(("bigfive_", "style_"))]
        values = [q for q in questions if q not in demographics + traits]
        groups = {"values": values, "traits_style": traits, "demographics": demographics}
        assert sum(map(len, groups.values())) == len(questions) == 20
    paths = [args.out_dir / f"review-requests-{name}-part{i}.jsonl" for i in range(args.parts)]
    files = [p.open("w") for p in paths]
    counts = {d: 0 for d in wanted}
    users = set()
    n = 0
    with gzip.open(SOURCE, "rt") as f:
        for line in f:
            user = json.loads(line)
            for source_domain, reviews in user["interactions"].items():
                domain = DOMAINS[source_domain]
                if domain not in wanted:
                    continue
                for index, r in enumerate(reviews):
                    if not (r.get("text") or "").strip():
                        continue
                    review_id = f"{user['user_id']}:{source_domain}:{index}"
                    for group, ids in groups.items():
                        row = {
                            "case_id": review_id if group == "all" else f"{review_id}#{group}",
                            "domain": domain,
                            "review_id": review_id,
                            "group": group,
                            "request": {
                                "state": {
                                    "evidence_policy": template["state"]["evidence_policy"],
                                    "review_title": r.get("title") or "",
                                    "review_text": r["text"],
                                },
                                "questions": {q: questions[q] for q in ids},
                            },
                        }
                        files[n % args.parts].write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
                    counts[domain] += 1
                    users.add(user["user_id"])
    for handle in files:
        handle.close()
    manifest = {
        "source_sha256": SOURCE_SHA256,
        "domains": counts,
        "users": len(users),
        "parts": {
            p.name: {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "rows": sum(1 for _ in p.open()),
            }
            for p in paths
        },
    }
    (args.out_dir / f"review-requests-{name}-manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
