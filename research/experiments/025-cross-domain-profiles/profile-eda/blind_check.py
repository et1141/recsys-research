"""Blind check of the preference answers: 96 short reviews, judged before the model answers were shown.

Sample: reviews of 80-420 characters; per axis 8 with a clear stated preference (known > 0.5, |score| > 0.5)
and 4 where the model says "unknown" (known < 0.2); shuffled. The rater (Claude, one rater) saw the axis and the
text and wrote H (high pole), L (low pole) or U (the text says nothing). The rater knew the 2:1 mix.
"""

import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "artifacts/blind-check.json"
DATA = Path(
    "/Users/adrianwalczak/Files/recsys-research/data/local/exp025-coldstart/reviews.parquet"
)
AXES = [
    "pace",
    "complexity",
    "intensity",
    "originality",
    "tonal_levity",
    "character_vs_plot",
    "sexual_sensuality",
    "character_warmth",
]
JUDGE = [
    "U",
    "U",
    "L",
    "U",
    "U",
    "H",
    "H",
    "U",
    "H",
    "U",
    "L",
    "U",
    "U",
    "L",
    "U",
    "L",
    "U",
    "U",
    "L",
    "U",
    "H",
    "U",
    "H",
    "H",
    "U",
    "U",
    "U",
    "H",
    "H",
    "H",
    "H",
    "L",
    "H",
    "U",
    "U",
    "H",
    "U",
    "H",
    "H",
    "H",
    "U",
    "U",
    "U",
    "U",
    "H",
    "H",
    "H",
    "H",
    "U",
    "L",
    "U",
    "L",
    "H",
    "H",
    "U",
    "U",
    "L",
    "U",
    "H",
    "U",
    "H",
    "U",
    "U",
    "U",
    "U",
    "H",
    "L",
    "L",
    "H",
    "U",
    "U",
    "H",
    "L",
    "U",
    "H",
    "H",
    "U",
    "U",
    "H",
    "U",
    "H",
    "U",
    "U",
    "U",
    "U",
    "H",
    "L",
    "H",
    "H",
    "U",
    "U",
    "U",
    "U",
    "H",
    "U",
    "U",
]


def wilson(k, n, z=1.96):
    p, den = k / n, 1 + z * z / n
    mid, half = (
        (p + z * z / (2 * n)) / den,
        z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den,
    )
    return [round(mid - half, 3), round(min(1.0, mid + half), 3)]


def main():
    d = pd.read_parquet(DATA)
    d = d[d.chars.between(80, 420)]
    parts = []
    for i, a in enumerate(AXES):
        q, k = d[f"preference_{a}"], d[f"known_preference_{a}"]
        parts.append(
            d[(k > 0.5) & (q.abs() / k > 0.5)]
            .sample(8, random_state=100 + i)
            .assign(axis=a, kind="stated")
        )
        parts.append(
            d[k < 0.2].sample(4, random_state=200 + i).assign(axis=a, kind="unknown")
        )
    s = pd.concat(parts).sample(frac=1, random_state=7).reset_index(drop=True)
    assert len(s) == len(JUDGE) == 96
    rows = []
    for r, judge in zip(s.to_dict("records"), JUDGE, strict=False):
        score = r[f"preference_{r['axis']}"]
        model = "U" if r["kind"] == "unknown" else "H" if score > 0 else "L"
        rows.append(
            {
                "domain": r["domain"],
                "review_id": r["review_id"],
                "axis": r["axis"],
                "score": round(score, 3),
                "model": model,
                "judge": judge,
            }
        )
    stated, unknown = (
        [r for r in rows if r["model"] != "U"],
        [r for r in rows if r["model"] == "U"],
    )
    same = sum(r["model"] == r["judge"] for r in stated)
    summary = {
        "stated_n": len(stated),
        "stated_same_pole": same,
        "stated_same_pole_ci95": wilson(same, len(stated)),
        "stated_opposite_pole": sum(
            r["judge"] not in ("U", r["model"]) for r in stated
        ),
        "stated_no_evidence_in_text": sum(r["judge"] == "U" for r in stated),
        "unknown_n": len(unknown),
        "unknown_confirmed": sum(r["judge"] == "U" for r in unknown),
        "unknown_confirmed_ci95": wilson(
            sum(r["judge"] == "U" for r in unknown), len(unknown)
        ),
    }
    OUT.write_text(json.dumps({"summary": summary, "reviews": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
