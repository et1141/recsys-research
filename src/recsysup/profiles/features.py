"""Window-level feature tables exported from the extraction store, and feature profiles.

Table format (``<dataset directory>/features/<name>.npz``, no pickles):

- ``review_ids`` [R] str: every split review id (train, valid and test). The
  export does no split filtering; profile builders select stage-train rows.
- ``units`` [R] str: unit key per review, the SHA-256 of its normalized text
  (``review:<id>`` when the normalized text is empty).
- ``feature_ids`` [F] str (sorted), ``types`` [F] str (noul, score, choice),
  ``options`` [F, Lmax] str: answer slots, "" padding. NOUL has one slot
  ("true"); score slots are level indices "0".."L-1"; choice slots are the
  option ids in stored definition order.
- ``window_review`` [W] int64: review index of each extraction window, sorted
  by review and then window start. Whitespace-only reviews have no windows.
- ``values`` [W, F, Lmax] float32: the window answers, NaN padding. NOUL holds
  the probability; score and choice hold the distribution, divided by its sum
  (the store accepts 4-decimal rounding).
- ``meta``: JSON with format version, recipe id, store dataset, feature versions.

Window -> review aggregation stays selectable because windows are kept.
"""

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

import numpy as np

from recsysup.data.amazon_magazine import normalize_text, sha256
from recsysup.extraction.schema import probability
from recsysup.profiles.aggregate import USER_NOUL, WINDOW_NOUL, unit_means
from recsysup.profiles.spec import feature_types

FORMAT = 1


def _options(feature: dict) -> list[str]:
    question = feature["question"]
    if question["type"] == "noul":
        return ["true"]
    if question["type"] == "score":
        return [str(i) for i in range(len(question["criteria"]))]
    return list(question["criteria"])


def _answer(value: str, kind: str, options: list[str]) -> list[float]:
    answer = json.loads(value)
    if answer.get("type") != kind:
        raise ValueError("answer type differs from the feature definition")
    if kind == "noul":
        return [probability(answer["noul"])]
    probs = answer.get("probabilities")
    if not isinstance(probs, dict) or set(probs) != set(options):
        raise ValueError("answer options differ from the feature definition")
    p = np.array([probability(probs[o]) for o in options])
    if abs(p.sum() - 1) > 5e-5 * len(p) + 1e-6:
        raise ValueError("answer distribution does not sum to one")
    return (p / p.sum()).tolist()


def export_feature_table(
    store_path,
    entry,
    recipe_id: str,
    feature_ids: list[str],
    out: Path,
    *,
    review_ids=None,
) -> str:
    """Export window answers of all split reviews; return the file SHA-256.

    Every nonblank review must have complete extraction: windows that do not
    overlap, leave only whitespace uncovered, and answer every feature with the
    recipe's feature version.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; feature tables are immutable")
    if review_ids is None:
        from recsysup.datasets import load_split

        split = load_split(entry.name)
        review_ids = {
            r.review_id for p in (split.train, split.valid, split.test) for r in p
        }
    review_ids = sorted({str(r) for r in review_ids})
    if len(set(feature_ids)) != len(feature_ids) or not feature_ids:
        raise ValueError("feature ids must be unique and nonempty")
    uri = Path(store_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("unsupported extraction store schema")
        row = db.execute("SELECT definition FROM recipes WHERE id=?", (recipe_id,))
        definition = row.fetchone()
        if definition is None:
            raise ValueError(f"unknown recipe {recipe_id}")
        defs = {f["id"]: f for f in json.loads(definition[0])["features"]}
        if missing := set(feature_ids) - set(defs):
            raise ValueError(f"recipe lacks features {sorted(missing)}")
        features = [defs[f] for f in sorted(feature_ids)]
        options = [_options(f) for f in features]
        width = max(map(len, options))
        query = "SELECT r.review_id, r.text_hash, t.text FROM reviews r JOIN texts t"
        query += " ON t.hash = r.text_hash WHERE r.dataset=?"
        stored = {r: (h, t) for r, h, t in db.execute(query, (entry.store_dataset,))}
        if missing := [r for r in review_ids if r not in stored]:
            raise ValueError(
                f"{len(missing)} reviews missing from store, e.g. {missing[0]}"
            )
        units, window_review, values = [], [], []
        for index, rid in enumerate(review_ids):
            digest, text = stored[rid]
            normal = normalize_text(text)
            unit = hashlib.sha256(normal.encode()).hexdigest()
            units.append(unit if normal else f"review:{rid}")
            windows = db.execute(
                "SELECT id, start, end FROM windows WHERE text_hash=? AND recipe_id=?"
                " ORDER BY start, end",
                (digest, recipe_id),
            ).fetchall()
            if text.strip() and not windows:
                raise ValueError(f"review {rid} has no extraction windows")
            covered = 0
            for window_id, start, end in windows:
                if (
                    not covered <= start < end <= len(text)
                    or text[covered:start].strip()
                ):
                    raise ValueError(
                        f"review {rid}: windows overlap or leave text uncovered"
                    )
                covered = end
                query = "SELECT feature_id, feature_version, value FROM answers"
                answers = {
                    f: (version, value)
                    for f, version, value in db.execute(
                        f"{query} WHERE window_id=?", (window_id,)
                    )
                }
                window = np.full((len(features), width), np.nan, dtype=np.float32)
                for j, feature in enumerate(features):
                    version, value = answers.get(feature["id"], (None, None))
                    if version != feature["version"]:
                        raise ValueError(
                            f"window {window_id} lacks {feature['id']} v{feature['version']}"
                        )
                    p = _answer(value, feature["question"]["type"], options[j])
                    window[j, : len(p)] = p
                window_review.append(index)
                values.append(window)
            if text[covered:].strip():
                raise ValueError(f"review {rid}: trailing text is not covered")
    meta = {
        "format": FORMAT,
        "recipe_id": recipe_id,
        "store_dataset": entry.store_dataset,
        "feature_versions": {f["id"]: f["version"] for f in features},
    }
    arrays = {
        "review_ids": np.array(review_ids, dtype=str),
        "units": np.array(units, dtype=str),
        "feature_ids": np.array([f["id"] for f in features], dtype=str),
        "types": np.array([f["question"]["type"] for f in features], dtype=str),
        "options": np.array([o + [""] * (width - len(o)) for o in options], dtype=str),
        "window_review": np.array(window_review, dtype=np.int64),
        "values": np.stack(values)
        if values
        else np.zeros((0, len(features), width), np.float32),
        "meta": np.array(json.dumps(meta, sort_keys=True)),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, out)
    return sha256(out)


def load_table(path: Path, expected: str) -> dict[str, np.ndarray]:
    if sha256(Path(path)) != expected:
        raise ValueError(f"feature table checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        table = {key: data[key] for key in data.files}
    if json.loads(str(table["meta"]))["format"] != FORMAT or np.any(
        np.diff(table["window_review"]) < 0
    ):
        raise ValueError("unsupported feature table format or window order")
    return table


def feature_profiles(profile: dict, rows, users: list[str], table: dict):
    """User profiles [n_users, D] from stage-train rows only.

    Returns (profiles, layout, inputs, usable): layout holds (type, start,
    size, unknown index) per feature; inputs maps each aggregated review id
    to a digest of its window values and unit; usable is the set of row
    review ids with at least one window.
    """
    fids = list(table["feature_ids"])
    if missing := set(profile["features"]) - set(fids):
        raise ValueError(f"feature table lacks {sorted(missing)}")
    cols = [fids.index(f) for f in profile["features"]]
    layout, start = [], 0
    for j, f in zip(cols, profile["features"], strict=True):
        kind = str(table["types"][j])
        if kind != feature_types()[f]:
            raise ValueError(f"feature {f} has type {kind} in the table")
        options = [str(o) for o in table["options"][j] if o]
        size = 1 if kind == "noul" else len(options)
        unknown = (
            options.index("unknown")
            if kind == "choice" and "unknown" in options
            else -1
        )
        layout.append((kind, start, size, unknown))
        start += size
    index = {str(rid): i for i, rid in enumerate(table["review_ids"])}
    if missing := [r.review_id for r in rows if r.review_id not in index]:
        raise ValueError(f"feature table lacks {len(missing)} stage-train reviews")
    bounds = np.searchsorted(table["window_review"], np.arange(len(index) + 1))
    agg = profile["aggregation"]
    noul = [i for i, (kind, *_) in enumerate(layout) if kind == "noul"]
    by_user: dict[str, list] = {}
    inputs, usable = {}, set()
    for row in rows:
        i = index[row.review_id]
        windows = table["values"][bounds[i] : bounds[i + 1]][:, cols]
        if not len(windows):
            continue
        usable.add(row.review_id)
        unit = str(table["units"][i])
        review = []
        for (kind, _, size, _), w in zip(
            layout, windows.transpose(1, 0, 2), strict=True
        ):
            w = w[:, :size].astype(np.float64)
            review.append(
                WINDOW_NOUL[agg["noul"]["window"]](w) if kind == "noul" else w.mean(0)
            )
        by_user.setdefault(row.user, []).append((np.concatenate(review), unit))
        inputs[row.review_id] = hashlib.sha256(
            windows.tobytes() + unit.encode()
        ).hexdigest()
    profiles = np.zeros((len(users), start))
    for u, user in enumerate(users):
        if user not in by_user:
            continue
        values = np.stack([v for v, _ in by_user[user]])
        if profile["unit_dedup"]:
            values = unit_means(values, [unit for _, unit in by_user[user]])
        profiles[u] = values.mean(0)
        if noul:
            slots = [layout[i][1] for i in noul]
            params = {
                k: v for k, v in agg["noul"].items() if k not in ("window", "user")
            }
            profiles[u, slots] = USER_NOUL[agg["noul"]["user"]](
                values[:, slots], **params
            )
    return profiles, layout, inputs, usable
