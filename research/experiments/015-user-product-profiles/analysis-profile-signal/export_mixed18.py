"""Export per-review mixed18 score features from the extraction store (read-only).

For each review: the mean over its extraction windows of score/4 for the 10 score
features (5 values, technical expertise, 4 review-style scores). Windows are not
length-weighted. Choice features (demographics, lifestyle) are not exported.
Run on a lab host, not on the login node. Python standard library only.

    python3 export_mixed18.py /ziob/333490/features/runs/memorycd-18-20261206/extraction.sqlite out.jsonl.gz
"""

import gzip
import json
import sqlite3
import sys
from collections import defaultdict

SCORES = ["values_play", "values_aesthetics", "values_sensory_experience", "values_durability",
          "values_environmental_concern", "expertise_technical_knowledge", "review_detail_level",
          "review_analyticity", "review_emotional_intensity", "review_comparativeness"]

db = sqlite3.connect("file:" + sys.argv[1] + "?mode=ro", uri=True)
(recipe,) = db.execute("SELECT id FROM recipes").fetchone()
acc = defaultdict(lambda: defaultdict(list))  # text_hash -> feature -> [score/4 per window]
q = ("SELECT w.text_hash, a.feature_id, a.value FROM answers a JOIN windows w ON w.id = a.window_id "
     f"WHERE w.recipe_id = ? AND a.feature_id IN ({','.join('?' * len(SCORES))})")
for n, (h, f, v) in enumerate(db.execute(q, (recipe, *SCORES))):
    acc[h][f].append(json.loads(v)["score"] / 4)
    if n % 1_000_000 == 0:
        print(n, flush=True)
with gzip.open(sys.argv[2], "wt") as out:
    for rid, h in db.execute("SELECT review_id, text_hash FROM reviews"):
        a = acc.get(h)
        row = {"review_id": rid, "s": {f: sum(a[f]) / len(a[f]) for f in SCORES if a and a[f]} if a else {}}
        out.write(json.dumps(row) + "\n")
print("done", len(acc), flush=True)
