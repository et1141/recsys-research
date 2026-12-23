"""Check artifacts/labels/*.json and artifacts/synthesis.json and compute the support of each candidate.

Run: python3 check_synthesis.py
Writes artifacts/candidate_support.csv. Support of a cluster labelled "mixed" is an upper bound.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
REGISTRY = HERE.parent.parent / "candidates.csv"
KEEP_033 = {
    "grounded_realism_vs_theatricality",
    "violence_gore",
    "franchise_continuity_vs_reinvention",
    "vintage_era_vs_modern_style",
}
DROP_033 = {
    "emotional_sentimentality_vs_restraint",
    "irreverent_profanity_offensiveness_tolerance",
    "ending_optimism_vs_bleak_tragedy",
    "disturbing_dread_vs_fun_thrills",
}
DEFER_033 = {"humor_subtlety_vs_crudeness", "adaptation_fidelity"}
USER_TASTE_KINDS = {"horizontal_taste", "user_evaluative_lens"}
NEEDS_DECISION = {"taste_axis", "viewer_lens", "mixed"}
LABELS = NEEDS_DECISION | {"quality", "habit", "delivery"}


def forbidden_ids(registry: list[dict]) -> set[str]:
    closed = {r["canonical_id"] for r in registry if r["status"] in {"in_production", "rejected"}}
    reopened = {r["canonical_id"] for r in registry if r["status"] in {"backlog_unaudited", "deferred"}}
    return (closed | KEEP_033 | DROP_033) - reopened - DEFER_033


def rejected_clusters(entry: dict) -> list[str]:
    value = entry.get("source_clusters") or entry.get("cluster_id") or entry.get("source_cluster") or []
    return [value] if isinstance(value, str) else list(value)


def check(art: Path, registry_path: Path) -> tuple[list[str], list[dict]]:
    """Returns (errors, support rows)."""

    def read(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))

    errors: list[str] = []
    clusters = {c["cluster_id"] for c in read(art / "clusters.json")["clusters"]}
    mentions = {}
    members: dict[str, set[str]] = {c: set() for c in clusters}
    for line in (art / "mentions.jsonl").read_text(encoding="utf-8").splitlines():
        m = json.loads(line)
        mentions[m["id"]] = m
        if m["cluster_id"] in members:
            members[m["cluster_id"]].add(m["id"])
    parent = {}
    if (art / "subclusters.json").exists():
        for c in read(art / "subclusters.json")["clusters"]:
            members[c["cluster_id"]] = set(c["mention_ids"])
            parent[c["cluster_id"]] = c["parent_id"]

    sent = [c["cluster_id"] for p in sorted((art / "label_batches").glob("label_*.json")) for c in read(p)["clusters"]]
    given = [x for p in sorted((art / "labels").glob("*.json")) for x in read(p)["labels"]]
    n_labels = Counter(x["cluster_id"] for x in given)
    for c in sent:
        if n_labels[c] != 1:
            errors.append(f"{c}: {n_labels[c]} labels (expected 1)")
    errors += [f"{c}: labelled but not sent for labelling" for c in sorted(set(n_labels) - set(sent))]
    errors += [f"{x['cluster_id']}: unknown label {x['label']!r}" for x in given if x["label"] not in LABELS]
    label = {x["cluster_id"]: x["label"] for x in given}

    synthesis = read(art / "synthesis.json")
    with registry_path.open(encoding="utf-8") as f:
        forbidden = forbidden_ids(list(csv.DictReader(f)))
    ids = Counter(c["canonical_id"] for c in synthesis["candidates"])
    errors += [f"{i}: canonical_id used {n} times" for i, n in ids.items() if n > 1]
    errors += [f"{i}: canonical_id collides with a closed axis" for i in ids if i in forbidden]

    covered: set[str] = set()
    rows = []
    for cand in synthesis["candidates"]:
        sources = cand.get("source_clusters") or []
        if not sources:
            errors.append(f"{cand['canonical_id']}: no source_clusters")
        unknown = [s for s in sources if s not in members]
        errors += [f"{cand['canonical_id']}: unknown source cluster {s}" for s in unknown]
        covered |= set(sources)
        # union: a parent cluster and its subcluster must not count a mention twice
        ms = [mentions[i] for i in sorted(set().union(*(members[s] for s in sources if s in members)))]
        streams = sorted({m["stream"] for m in ms})
        iters = Counter(m["iter"] for m in ms)
        rows.append(
            {
                "canonical_id": cand["canonical_id"],
                "source_clusters": ";".join(sources),
                "n_mentions": len(ms),
                "n_source_units": len({m["source_id"] for m in ms}),
                "streams": ";".join(streams),
                "n_streams": len(streams),
                "n_mentions_iter01": iters["i1"],
                "n_mentions_iter02": iters["i2"],
                "user_taste_share": round(sum(m["kind"] in USER_TASTE_KINDS for m in ms) / max(1, len(ms)), 3),
                "explicit_preference": sum(m["evidence_level"] == "explicit_preference" for m in ms),
                "c2_multi_film": sum(
                    m["stream"] == "c2" and int(m["flags"].get("n_films_evidenced", 0)) >= 2 for m in ms
                ),
                "c2_both_like_dislike": sum(
                    m["stream"] == "c2" and bool(m["flags"].get("explains_both_like_and_dislike")) for m in ms
                ),
                "c3_twin_split": sum(
                    m["stream"] == "c3" and bool(m["flags"].get("splits_similar_viewers_by_taste")) for m in ms
                ),
                "mixed_source": str(any(label.get(s) == "mixed" for s in sources)).lower(),
            }
        )

    for entry in synthesis["rejected"]:
        names = rejected_clusters(entry)
        if not names:
            errors.append(f"rejected entry without a cluster id: {entry}")
        errors += [f"rejected: unknown source cluster {s}" for s in names if s not in members]
        covered |= set(names)

    covered_parents = {parent[c] for c in covered if c in parent}
    for c, kind in sorted(label.items()):
        if kind in NEEDS_DECISION and c not in covered and c not in covered_parents:
            errors.append(f"{c}: labelled {kind} but neither used nor rejected")
    return errors, rows


def main() -> None:
    errors, rows = check(ART, REGISTRY)
    if rows:
        with (ART / "candidate_support.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)} candidates, {len(errors)} errors")
    print("\n".join(errors))
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
