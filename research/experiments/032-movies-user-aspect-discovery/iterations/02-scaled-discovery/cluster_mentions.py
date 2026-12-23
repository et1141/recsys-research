"""Cluster the mentions of EXP-032 iterations 01 and 02 together (offline MiniLM).

Run from the worktree root:
  KMP_USE_SHM=0 OMP_NUM_THREADS=1 PYTHONPATH=.venv/lib/python3.12/site-packages:src \
    /opt/homebrew/bin/python3.12 \
    research/experiments/032-movies-user-aspect-discovery/iterations/02-scaled-discovery/cluster_mentions.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

HERE = Path(__file__).resolve().parent
ITER01_DIR = HERE.parent / "01-method-c-plus"

# Importing iteration 01 also sets the Hugging Face offline variables.
_spec = importlib.util.spec_from_file_location("iter01_cluster", ITER01_DIR / "cluster_candidates.py")
it1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(it1)

SEED = 2026122302
THRESHOLDS = tuple(round(t / 100, 2) for t in range(24, 57, 2))
MAX_CLUSTER_SHARE = 0.05
SWAP_MIN_MEDIAN = 0.9
MAX_LABEL_BYTES = 40_000
STREAMS = ("c0", "c1", "c2", "c3")
ID_KEYS = ("review_id", "pair_id", "dossier_id", "twin_pair_id")
FLAG_KEYS = (
    "agreed_work_property_diff_taste",
    "n_films_evidenced",
    "explains_both_like_and_dislike",
    "splits_similar_viewers_by_taste",
)


def output_files(only_iter01: bool) -> list[tuple[str, Path]]:
    """One output per batch file, in both iterations. Fails if one is missing."""
    iters = [("i1", ITER01_DIR)] + ([] if only_iter01 else [("i2", HERE)])
    files = []
    for name, root in iters:
        batches = sorted((root / "artifacts" / "batches").glob("c[0-3]_*.json"))
        assert batches, f"no batches in {root}"
        files += [(name, root / "artifacts" / "outputs" / b.name) for b in batches]
    missing = [str(p) for _, p in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} discovery outputs: {missing}")
    return files


def load_mentions(files: list[tuple[str, Path]]) -> list[dict]:
    mentions = []
    remapped = 0
    for iteration, path in files:
        for k, m in enumerate(json.loads(path.read_text(encoding="utf-8"))["mentions"]):
            kind = str(m.get("kind", "")).strip()
            if kind != "edition_delivery_noise" and kind not in it1.NON_NOISE_KINDS:
                kind = "horizontal_taste" if kind == "taste" else "vertical_quality"
                remapped += 1
            mentions.append(
                {
                    "id": f"{iteration}:{path.stem}:{k}",
                    "iter": iteration,
                    "stream": path.name[:2],
                    "source_id": next(str(m[key]) for key in ID_KEYS if key in m),
                    "name": str(m["name"]),
                    "low_pole": str(m.get("low_pole", "")),
                    "high_pole": str(m.get("high_pole", "")),
                    "kind": kind,
                    "evidence_level": m.get("evidence_level", "unknown"),
                    "quote": it1.quote_preview(m),
                    "flags": {key: m[key] for key in FLAG_KEYS if key in m},
                    "cluster_id": None,
                }
            )
    if remapped:
        print(f"Remapped {remapped} unknown kinds (same rule as iteration 01).")
    return mentions


def phrase(m: dict, swap: bool = False) -> str:
    low, high = m["low_pole"], m["high_pole"]
    if swap:
        low, high = high, low
    return f"{m['name']}: {low} versus {high}"


def embed(mentions: list[dict]) -> tuple[np.ndarray, float, bool]:
    """Embeddings, median pole-swap cosine on iteration 01, and whether both orders are averaged."""
    tokenizer = it1.AutoTokenizer.from_pretrained(it1.MODEL_NAME, local_files_only=True)
    model = it1.AutoModel.from_pretrained(it1.MODEL_NAME, local_files_only=True).eval()

    def run(items: list[dict], swap: bool = False) -> np.ndarray:
        return it1.embed_texts([phrase(m, swap) for m in items], tokenizer, model)

    first = [m for m in mentions if m["iter"] == "i1"]
    median = float(np.median((run(first) * run(first, swap=True)).sum(axis=1)))
    emb = run(mentions)
    average = median < SWAP_MIN_MEDIAN
    if average:
        emb = emb + run(mentions, swap=True)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb, median, average


def scan_thresholds(emb: np.ndarray, thresholds=THRESHOLDS) -> tuple[list[dict], dict[float, np.ndarray]]:
    scan, labels_by = [], {}
    for t in thresholds:
        labels = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage="average", distance_threshold=t
        ).fit_predict(emb)
        sizes = np.bincount(labels)
        ok = 2 <= len(sizes) < len(emb)
        scan.append(
            {
                "threshold": t,
                "n_clusters": int(len(sizes)),
                "n_clusters_ge3": int((sizes >= 3).sum()),
                "n_singletons": int((sizes == 1).sum()),
                "largest_share": float(sizes.max() / len(emb)),
                "share_in_ge3": float(sizes[sizes >= 3].sum() / len(emb)),
                "cosine_silhouette": float(silhouette_score(emb, labels, metric="cosine")) if ok else None,
            }
        )
        labels_by[t] = labels
    return scan, labels_by


def choose_threshold(scan: list[dict]) -> float:
    """Largest cluster <=5% of mentions, then the most mentions in clusters >=3; ties: lower threshold."""
    eligible = [s for s in scan if s["largest_share"] <= MAX_CLUSTER_SHARE]
    if not eligible:
        raise ValueError("no threshold keeps the largest cluster within the limit")
    return min(eligible, key=lambda s: (-s["share_in_ge3"], s["threshold"]))["threshold"]


def cluster_record(cluster_id: str, members: list[dict], emb: np.ndarray) -> dict:
    centroid = emb.mean(axis=0)
    order = np.argsort(-(emb @ (centroid / max(np.linalg.norm(centroid), 1e-9))), kind="stable")
    ranked = [members[i] for i in order]
    first_of_name: dict[str, dict] = {}
    for m in ranked:
        first_of_name.setdefault(m["name"], m)
    reps = list(first_of_name.values())[:10]
    reps += [m for m in ranked if m not in reps][: 10 - len(reps)]

    streams = Counter(m["stream"] for m in members)
    kinds = Counter(m["kind"] for m in members)
    evidence = Counter(m["evidence_level"] for m in members)

    def flagged(stream: str, key: str) -> int:
        return sum(1 for m in members if m["stream"] == stream and m["flags"].get(key))

    return {
        "cluster_id": cluster_id,
        "n_mentions": len(members),
        "n_distinct_source_units": len({m["source_id"] for m in members}),
        "stream_counts": {s: streams.get(s, 0) for s in STREAMS},
        "kind_counts": dict(kinds),
        "user_taste_share": round(sum(kinds[k] for k in it1.USER_TASTE_KINDS) / len(members), 3),
        "iter_counts": dict(Counter(m["iter"] for m in members)),
        "explicit_pref_count": evidence.get("explicit_preference", 0),
        "c1_agreed_diff_taste": flagged("c1", "agreed_work_property_diff_taste"),
        "c2_multi_film_count": sum(
            1 for m in members if m["stream"] == "c2" and int(m["flags"].get("n_films_evidenced", 0)) >= 2
        ),
        "c2_both_like_dislike": flagged("c2", "explains_both_like_and_dislike"),
        "c3_twin_split_count": flagged("c3", "splits_similar_viewers_by_taste"),
        "representatives": [
            {k: m[k] for k in ("name", "low_pole", "high_pole", "stream", "kind", "quote")} for m in reps
        ],
    }


def needs_label(c: dict) -> bool:
    if c["n_mentions"] >= 3:
        return True
    return c["n_distinct_source_units"] == 2 and c["stream_counts"]["c2"] + c["stream_counts"]["c3"] > 0


def write_label_batches(clusters: list[dict], out_dir: Path) -> list[int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("label_*.json"):
        old.unlink()
    todo = [c for c in clusters if needs_label(c)]
    order = np.random.default_rng(SEED).permutation(len(todo))

    def dump(batch: list[dict]) -> str:
        return json.dumps({"clusters": batch}, ensure_ascii=False, separators=(",", ":")) + "\n"

    batches: list[list[dict]] = [[]]
    for i in order:
        if batches[-1] and len(dump(batches[-1] + [todo[i]]).encode("utf-8")) > MAX_LABEL_BYTES:
            batches.append([])
        batches[-1].append(todo[i])
    sizes = []
    for k, batch in enumerate(batches, start=1):
        path = out_dir / f"label_{k:02d}.json"
        path.write_text(dump(batch), encoding="utf-8")
        sizes.append(path.stat().st_size)
        assert sizes[-1] <= MAX_LABEL_BYTES, f"{path.name}: one cluster is larger than the batch limit"
    return sizes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-iter01", action="store_true", help="dry run on iteration 01, writes to a temp dir")
    args = parser.parse_args()
    out_dir = Path(tempfile.mkdtemp(prefix="exp032_iter01_")) if args.only_iter01 else HERE / "artifacts"

    mentions = load_mentions(output_files(args.only_iter01))
    content = [m for m in mentions if m["kind"] != "edition_delivery_noise"]
    n_noise = len(mentions) - len(content)
    print(f"{len(content)} content mentions + {n_noise} edition/delivery noise")

    emb, swap_median, averaged = embed(content)
    scan, labels_by = scan_thresholds(emb)
    threshold = choose_threshold(scan)

    groups: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels_by[threshold]):
        groups[int(label)].append(i)
    clusters = []
    for k, idxs in enumerate(sorted(groups.values(), key=lambda g: (-len(g), g[0]))):
        cluster_id = f"k{k:03d}"
        for i in idxs:
            content[i]["cluster_id"] = cluster_id
        if len(idxs) >= 2:
            clusters.append(cluster_record(cluster_id, [content[i] for i in idxs], emb[idxs]))

    ge3 = [c for c in clusters if c["n_mentions"] >= 3]
    is_taste = np.array([m["kind"] in it1.USER_TASTE_KINDS for m in content], dtype=np.float64)
    chosen = next(s for s in scan if s["threshold"] == threshold)
    label_sizes = write_label_batches(clusters, out_dir / "label_batches")
    diagnostics = {
        "iterations": sorted({m["iter"] for m in mentions}),
        "content_mentions": len(content),
        "noise_mentions_filtered": n_noise,
        "pole_swap_median_cosine_iter01": round(swap_median, 4),
        "pole_orders_averaged": averaged,
        "chosen_distance_threshold": threshold,
        "cosine_silhouette": chosen["cosine_silhouette"],
        "n_clusters_total": chosen["n_clusters"],
        "n_clusters_ge3": len(ge3),
        "n_clusters_eq2": len(clusters) - len(ge3),
        "n_singletons": chosen["n_singletons"],
        "share_in_ge3": chosen["share_in_ge3"],
        "largest_share": chosen["largest_share"],
        "pre_cluster_user_taste_share": round(float(is_taste.mean()), 4),
        "cluster_ge3_majority_taste_share": round(
            sum(c["user_taste_share"] > 0.5 for c in ge3) / max(1, len(ge3)), 4
        ),
        "random_grouping_majority_taste_baseline": round(
            it1.random_majority_baseline(is_taste, [c["n_mentions"] for c in ge3]), 4
        ),
        "n_label_batches": len(label_sizes),
        "n_clusters_to_label": sum(needs_label(c) for c in clusters),
        "threshold_scan": scan,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mentions.jsonl").write_text(
        "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in mentions), encoding="utf-8"
    )
    (out_dir / "clusters.json").write_text(
        json.dumps({"clusters": clusters}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    (out_dir / "clustering_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in diagnostics.items() if k != "threshold_scan"}, indent=2))
    for s in scan:
        print(f"  t={s['threshold']:.2f} clusters={s['n_clusters']} ge3={s['n_clusters_ge3']} "
              f"largest={s['largest_share']:.3f} in_ge3={s['share_in_ge3']:.3f} sil={s['cosine_silhouette']:.4f}")
    print(f"label batch bytes: {label_sizes}")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
