"""Freeze the EXP-032 iteration 02 pilot: a user-complete subset of the EXP-033 sample and a blind audit set.

Run from the repository root with Python 3.12:
  python research/experiments/032-movies-user-aspect-discovery/iterations/02-scaled-discovery/prepare_pilot.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from itertools import batched
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITER1 = HERE.parent / "01-method-c-plus"
sys.path.insert(0, str(ITER1))
from prepare_discovery_and_audit import hash_unit

SEED = 2026122302
H_MIN = 0.75
DENSE_USERS = 400
DENSE_PER_USER = 15
SHORT_REVIEWS = 1000
AUDIT_PER_COHORT = 100
AUDIT_MIN_WORDS = 25
AUDIT_CHARS = 4500
AUDIT_BATCH = 20
AUDIT_BATCH_BYTES = 45_000
SHARD_SIZE = 48
SOURCE = Path("data/local/exp033")
OUT = Path("data/local/exp032-i2")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def body(text):
    """Review text without the "Title: ..." line that EXP-033 put in front of it."""
    return text.split("\n\n", 1)[1] if text.startswith("Title: ") else text


def in_h(row):
    return hash_unit("u", row["user"]) >= H_MIN and hash_unit("i", row["item"]) >= H_MIN


def select(
    rows,
    texts,
    seed=SEED,
    dense_users=DENSE_USERS,
    short_reviews=SHORT_REVIEWS,
    per_cohort=AUDIT_PER_COHORT,
):
    """Choose the audit reviews from the whole sample, then whole users around them.

    rows: manifest rows (dicts of strings). Returns (subset rows, audit rows, availability).
    """
    rng = random.Random(seed)
    histories = {}
    for row in sorted(rows, key=lambda r: int(r["review_id"])):
        histories.setdefault(row["user"], []).append(row)
    audit, chosen, availability = [], {}, {}
    for cohort in ("short", "dense"):
        eligible = [
            r
            for history in histories.values()
            for r in history
            if r["cohort"] == cohort
            and in_h(r)
            and len(body(texts[r["review_id"]]).split()) >= AUDIT_MIN_WORDS
        ]
        availability[cohort] = {
            "reviews": len(eligible),
            "users": len({r["user"] for r in eligible}),
        }
        rng.shuffle(eligible)
        picked = {}
        for row in eligible:
            if len(picked) == per_cohort:
                break
            picked.setdefault(row["user"], row)
        audit.extend(picked.values())
        users = list(picked)
        others = [
            u
            for u, h in histories.items()
            if h[0]["cohort"] == cohort and u not in picked
        ]
        rng.shuffle(others)
        if cohort == "dense":
            users += others[: dense_users - len(users)]
            if len(users) != dense_users:
                raise ValueError(f"Only {len(users)} dense users")
        else:
            total = sum(len(histories[u]) for u in users)
            for user in others:
                if total >= short_reviews:
                    break
                users.append(user)
                total += len(histories[user])
        chosen.update({u: histories[u] for u in users})
    audit_ids = {r["review_id"] for r in audit}
    subset = sorted(
        (r for history in chosen.values() for r in history),
        key=lambda r: (r["review_id"] not in audit_ids, int(r["review_id"])),
    )
    return subset, audit, availability


def write_shards(out, subset, texts):
    """Write reviews/ shards, manifest.tsv and shards.sha256 in the EXP-033 format."""
    reviews = out / "reviews"
    reviews.mkdir(parents=True, exist_ok=False)
    hashes = []
    with (out / "manifest.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(subset[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for index, rows in enumerate(batched(subset, SHARD_SIZE)):
            shard = f"{index:05d}-t1-movies"
            path = reviews / f"{shard}.jsonl"
            with path.open("w", encoding="utf-8") as file:
                for row in rows:
                    writer.writerow(row | {"shard": shard})
                    file.write(
                        json.dumps(
                            {
                                "review_id": row["review_id"],
                                "text": texts[row["review_id"]],
                            }
                        )
                        + "\n"
                    )
            hashes.append(f"{sha256(path)}  reviews/{path.name}\n")
    (out / "shards.sha256").write_text("".join(hashes))


def batch_documents(blind):
    """JSON documents of equal size (20 reviews), split further until each fits AUDIT_BATCH_BYTES."""
    count = -(-len(blind) // AUDIT_BATCH)
    while True:
        size = -(-len(blind) // count)
        documents = [
            json.dumps({"reviews": part}, indent=1, ensure_ascii=False) + "\n"
            for part in batched(blind, size)
        ]
        if all(len(d.encode("utf-8")) <= AUDIT_BATCH_BYTES for d in documents):
            return documents
        if size == 1:
            raise ValueError("One audit review exceeds the batch size limit")
        count += 1


def write_audit(artifacts, audit, texts, seed=SEED):
    """Blind batches with the text the model sees. Returns {opaque id: full length} of cut reviews."""
    order = sorted(audit, key=lambda r: int(r["review_id"]))
    random.Random(seed + 1).shuffle(order)
    batches = artifacts / "audit_batches"
    batches.mkdir(parents=True, exist_ok=False)
    key, blind, cut = {}, [], {}
    for index, row in enumerate(order, 1):
        opaque = f"a{index:03d}"
        key[opaque] = {k: row[k] for k in ("review_id", "user", "item", "cohort")}
        text = texts[row["review_id"]]
        if len(text) > AUDIT_CHARS:
            cut[opaque] = len(text)
        blind.append({"review_id": opaque, "text": text[:AUDIT_CHARS]})
    for index, document in enumerate(batch_documents(blind), 1):
        (batches / f"audit_{index:02d}.json").write_text(document, encoding="utf-8")
    (artifacts / "audit_key.json").write_text(json.dumps(key, indent=1) + "\n")
    return cut


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--artifacts", type=Path, default=HERE / "artifacts")
    args = parser.parse_args()
    for path in (
        args.out / "reviews",
        args.out / "manifest.tsv",
        args.artifacts / "audit_batches",
        args.artifacts / "audit_key.json",
    ):
        if path.exists():
            raise FileExistsError(path)

    with (args.source / "manifest.tsv").open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    texts = {}
    for shard in sorted({r["shard"] for r in rows}):
        for line in (
            (args.source / "reviews" / f"{shard}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ):
            record = json.loads(line)
            texts[record["review_id"]] = record["text"]
    if texts.keys() != {r["review_id"] for r in rows}:
        raise ValueError("Source shards differ from the source manifest")

    subset, audit, availability = select(rows, texts)
    write_shards(args.out, subset, texts)
    cut = write_audit(args.artifacts, audit, texts)
    print(
        f"Audit reviews cut at {AUDIT_CHARS} characters (id: full length): {cut or 'none'}"
    )

    counts = {
        cohort: {
            "users": len({r["user"] for r in subset if r["cohort"] == cohort}),
            "reviews": sum(r["cohort"] == cohort for r in subset),
            "audit_reviews": sum(r["cohort"] == cohort for r in audit),
        }
        for cohort in ("dense", "short")
    }
    provenance = {
        "seed": SEED,
        "source": str(args.source),
        "source_manifest_sha256": sha256(args.source / "manifest.tsv"),
        "manifest_sha256": sha256(args.out / "manifest.tsv"),
        "shards_sha256_sha256": sha256(args.out / "shards.sha256"),
        "audit_key_sha256": sha256(args.artifacts / "audit_key.json"),
        "script_sha256": sha256(Path(__file__)),
        "audit_h_eligible_in_whole_sample": availability,
        "audit_cut_reviews": cut,
        "cohorts": counts,
        "shards": len(list((args.out / "reviews").glob("*.jsonl"))),
    }
    (args.out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
