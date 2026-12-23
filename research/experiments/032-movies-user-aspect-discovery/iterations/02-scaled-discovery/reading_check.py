"""Blind reading check: are known preference answers supported by the text? New axes against accepted axes.

`prepare` writes batches without the origin of the axis or the model confidence; `score` joins the verdicts.
Run from the repository root with PYTHONPATH=<site-packages>:src.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

SEED, CAP = 2026122311, 4500
VERDICTS = ("supported", "wrong_direction", "not_supported")
OLD_025 = ("pace", "complexity", "intensity", "originality",
           "tonal_levity", "character_vs_plot", "sexual_sensuality", "character_warmth")  # fmt: skip
OLD_033 = ("grounded_realism", "violence_gore", "franchise_continuity", "vintage_era_style")


def questions(paths):
    return {
        f["id"].removeprefix("preference_"): f["question"]
        for p in paths
        for f in json.loads(Path(p).read_text())["features"]
        if f["id"].startswith("preference_")
    }


def prepare(args):
    sys.path.insert(0, str(HERE / "artifacts" / "review"))
    import score  # the reviewer's independent loader: stated values and probabilities

    selected = pd.read_csv(HERE / "artifacts/pilot/selected.csv").slug.tolist()
    new = questions(sorted(HERE.glob("features-pack-0*/movies.json")))
    i1 = HERE.parent / "01-method-c-plus"
    old = questions([*args.exp025_packs, *sorted(i1.glob("features-movies-pilot-pack-*/movies.json"))])
    axes = [(s, "new", new[s]) for s in selected]
    axes += [(s, "accepted", old[s]) for s in (*OLD_025, *OLD_033)]
    texts = {}
    for path in sorted(Path("data/local/exp032-i2/reviews").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            texts[str(row["review_id"])] = row["text"]
    ids = score.man.review_id.to_numpy()
    audit = {v["review_id"] for v in json.loads((HERE / "artifacts/audit_key.json").read_text()).values()}
    earlier = set(pd.read_csv(HERE / "artifacts/review/reading_sample.csv", dtype=str).review_id)
    if args.axes:
        axes = [a for a in axes if a[0] in args.axes]
        earlier |= set(pd.read_csv(HERE / "artifacts/reading/key.csv", dtype=str).review_id)
    out = HERE / "artifacts" / args.name
    allowed = np.array([i not in audit | earlier and len(texts[i]) <= CAP for i in ids])
    rng = np.random.default_rng(SEED)
    key = []
    for slug, group, question in axes:
        value = score.V[f"preference_{slug}"].to_numpy()
        if slug in OLD_025:
            known = score.old[f"known_preference_{slug}"].to_numpy()
        else:
            options, p = score.PROBS[f"preference_{slug}"]
            known = 1 - p[:, options.index("unknown")]
        pool = np.flatnonzero(np.isfinite(value) & allowed & (known > args.min_known))
        poles = [c for c in question["criteria"] if c != "unknown"]
        assert len(poles) == 3, (slug, poles)
        for n, i in enumerate(rng.choice(pool, args.per_axis, replace=False)):
            pole = poles[0 if value[i] < -1 / 3 else 2 if value[i] > 1 / 3 else 1]
            scope = re.sub(r".*PREFERENCE\.\s*", "", question["instructions"])
            key.append({"slug": slug, "group": group, "batch": n % args.batches, "review_id": ids[i],
                        "known": round(float(known[i]), 4), "value": round(float(value[i]), 4), "answer": pole,
                        "question": scope, "answer_text": question["criteria"][pole]})  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    order = rng.permutation(len(key))
    for n, k in enumerate(order):
        key[k]["item_id"] = f"q{n:03d}"
    for b in range(args.batches):
        items = [{"item_id": r["item_id"], "question": r["question"],
                  "answer": f"{r['answer']}: {r['answer_text']}", "review": texts[r["review_id"]]}
                 for r in sorted(key, key=lambda r: r["item_id"]) if r["batch"] == b]  # fmt: skip
        (out / f"batch_{b + 1:02d}.json").write_text(json.dumps({"items": items}, indent=1, ensure_ascii=False))
    pd.DataFrame(key).to_csv(out / "key.csv", index=False)
    print(len(key), "items;", len(axes), "axes")


def score_labels(args):
    out = HERE / "artifacts" / args.name
    key = pd.read_csv(out / "key.csv")
    labels, texts = [], {}
    for b in range(1, args.batches + 1):
        texts |= {i["item_id"]: i["review"] for i in json.loads((out / f"batch_{b:02d}.json").read_text())["items"]}
        labels += json.loads((out / f"labels_{b:02d}.json").read_text())["labels"]
    labels = pd.DataFrame(labels)
    assert set(labels.verdict) <= set(VERDICTS)
    assert sorted(labels.item_id) == sorted(key.item_id)
    squash = lambda t: re.sub(r"\W+", " ", t).lower().strip()
    bad = [r.item_id for r in labels.itertuples()
           if r.verdict != "not_supported" and (not r.quote or squash(r.quote) not in squash(texts[r.item_id]))]  # fmt: skip
    print("quotes that are not verbatim:", bad)
    d = key.merge(labels, on="item_id")
    table = pd.crosstab([d.group, d.slug], d.verdict).reindex(columns=VERDICTS, fill_value=0).reset_index()
    table.to_csv(out / "summary.csv", index=False)
    d.drop(columns=["quote", "question", "answer_text"]).to_csv(out / "verdicts.csv", index=False)
    print(table.sort_values(["group", "supported"]).to_string(index=False))
    print(pd.crosstab(d.group, d.verdict, normalize="index").round(3))
    d["confidence"] = pd.cut(d.known, [0.5, 0.65, 0.8, 1])
    print(d.assign(ok=d.verdict == "supported").groupby(["group", "confidence"], observed=True).ok.agg(["mean", "size"]).round(3))
    if d.group.nunique() < 2:
        return
    axis = d.assign(ok=d.verdict == "supported").groupby(["group", "slug"]).ok.mean()
    a, b = axis["accepted"].to_numpy(), axis["new"].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(5000)]
    print("new - accepted:", round(b.mean() - a.mean(), 3), np.percentile(draws, [2.5, 97.5]).round(3), "(axis bootstrap)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--exp025-packs", nargs="+", required=True)
    p.add_argument("--axes", nargs="+")
    p.add_argument("--per-axis", type=int, default=10)
    p.add_argument("--min-known", type=float, default=0.5)
    p.set_defaults(run=prepare)
    q = sub.add_parser("score")
    q.set_defaults(run=score_labels)
    for command in (p, q):
        command.add_argument("--name", default="reading")
        command.add_argument("--batches", type=int, default=5)
    args = parser.parse_args()
    args.run(args)
