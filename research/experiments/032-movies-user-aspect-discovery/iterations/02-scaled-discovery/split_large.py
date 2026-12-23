"""Cut every cluster with more than 30 mentions again (average linkage, cosine distance 0.36).

Reads artifacts/mentions.jsonl and writes artifacts/subclusters.json and artifacts/label_batches/label_11.json.
Existing cluster files are not changed. Run it like cluster_mentions.py.
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from string import ascii_lowercase

from sklearn.cluster import AgglomerativeClustering

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
MAX_MENTIONS = 30
THRESHOLD = 0.36

_spec = importlib.util.spec_from_file_location("cluster_mentions", HERE / "cluster_mentions.py")
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)


def main() -> None:
    mentions = [json.loads(line) for line in (ART / "mentions.jsonl").read_text(encoding="utf-8").splitlines()]
    groups: dict[str, list[dict]] = defaultdict(list)
    for m in mentions:
        if m["cluster_id"]:
            groups[m["cluster_id"]].append(m)
    large = {k: v for k, v in sorted(groups.items()) if len(v) > MAX_MENTIONS}
    diagnostics = json.loads((ART / "clustering_diagnostics.json").read_text())

    tokenizer = cm.it1.AutoTokenizer.from_pretrained(cm.it1.MODEL_NAME, local_files_only=True)
    model = cm.it1.AutoModel.from_pretrained(cm.it1.MODEL_NAME, local_files_only=True).eval()
    subclusters, singletons = [], {}
    for parent, members in large.items():
        emb = cm.it1.embed_texts([cm.phrase(m) for m in members], tokenizer, model)
        assert not diagnostics["pole_orders_averaged"], "the clustering averaged pole orders; do the same here"
        labels = AgglomerativeClustering(
            n_clusters=None, metric="cosine", linkage="average", distance_threshold=THRESHOLD
        ).fit_predict(emb)
        parts: dict[int, list[int]] = defaultdict(list)
        for i, label in enumerate(labels):
            parts[int(label)].append(i)
        ordered = sorted(parts.values(), key=lambda g: (-len(g), g[0]))
        singletons[parent] = [members[g[0]]["id"] for g in ordered if len(g) == 1]
        kept = [g for g in ordered if len(g) >= 2]
        assert len(kept) <= len(ascii_lowercase)
        for suffix, idxs in zip(ascii_lowercase, kept, strict=False):
            record = cm.cluster_record(parent + suffix, [members[i] for i in idxs], emb[idxs])
            record["parent_id"] = parent
            record["mention_ids"] = [members[i]["id"] for i in idxs]
            subclusters.append(record)

    payload = {"threshold": THRESHOLD, "clusters": subclusters, "singleton_mention_ids": singletons}
    (ART / "subclusters.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    batch = [
        {k: v for k, v in c.items() if k not in ("parent_id", "mention_ids")}
        for c in subclusters
        if cm.needs_label(c)
    ]
    text = json.dumps({"clusters": batch}, ensure_ascii=False, separators=(",", ":")) + "\n"
    assert len(text.encode("utf-8")) <= cm.MAX_LABEL_BYTES, "label_11 is larger than the batch limit"
    (ART / "label_batches" / "label_11.json").write_text(text, encoding="utf-8")

    for c in subclusters:
        names = [r["name"] for r in c["representatives"][:3]]
        print(c["cluster_id"], c["n_mentions"], "label" if cm.needs_label(c) else "no-label", names)
    print("singletons:", {k: len(v) for k, v in singletons.items()}, "label_11 bytes:", len(text.encode("utf-8")))


if __name__ == "__main__":
    main()
