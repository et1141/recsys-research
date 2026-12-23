"""Independent rescoring of the iteration 02 pilot (does not import analyze_pilot.py or analyze.py)."""
import gzip, json, csv
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd

D = Path(__file__).resolve().parents[2]
REV = D / "artifacts/review"
DATA = Path("data/local")
I1 = D.parent / "01-method-c-plus"
packs = json.loads((D / "artifacts/packs_manifest.json").read_text())
SLUGS = {f["slug"]: f["canonical_id"] for f in packs["features"].values()}

man = pd.read_csv(DATA / "exp032-i2/manifest.tsv", sep="\t", dtype={"review_id": str, "user": str, "item": str, "shard": str})
ids = set(man.review_id)

def schema(path):
    return {f["id"]: list(f["question"]["criteria"]) for f in json.loads(path.read_text())["features"]}

NWIN = defaultdict(int)
def load(outdir, sch, track=False):
    acc, n = {}, defaultdict(int)
    for p in sorted(outdir.glob("*/answers.jsonl.gz")):
        with gzip.open(p, "rt") as fh:
            next(fh)
            for line in fh:
                r = json.loads(line)
                rid = str(r["review_id"])
                if rid not in ids:
                    continue
                n[rid] += 1
                a = acc.setdefault(rid, {})
                for q, opts in sch.items():
                    a[q] = a.get(q, 0) + np.array([r["answers"][q][o] for o in opts])
    if track:
        for k, v in n.items():
            NWIN[k] = max(NWIN[k], v)
    cols, probs = {}, {}
    order = man.review_id.tolist()
    for q, opts in sch.items():
        P = np.array([acc[i][q] / n[i] for i in order])
        probs[q] = (opts, P)
        keep = [j for j, o in enumerate(opts) if o != "unknown"]
        known = 1 - P[:, opts.index("unknown")]
        value = P[:, keep] @ np.linspace(-1, 1, len(keep))
        cols[q] = np.where(known > 0.5, value / np.where(known > 0, known, 1), np.nan)
    return cols, probs

V, PROBS = {}, {}
for pack in packs["packs"]:
    name = pack["pack"].removeprefix("features-")
    c, p = load(DATA / "exp032-i2/out" / name, schema(D / pack["pack"] / "movies.json"), True)
    V.update(c); PROBS.update(p)
for x in "ab":
    c, p = load(DATA / "exp033" / x / "out", schema(I1 / f"features-movies-pilot-pack-{x}/movies.json"))
    V.update(c); PROBS.update(p)
V = pd.DataFrame(V, index=man.index)

old = pd.read_parquet(DATA / "exp025-coldstart/reviews.parquet", filters=[("domain", "==", "movies")])
old["review_id"] = old.review_id.astype(str)
old = old.drop_duplicates("review_id").set_index("review_id").reindex(man.review_id)
AX = ["pace", "complexity", "intensity", "originality", "tonal_levity", "character_vs_plot", "sexual_sensuality", "character_warmth"]
E25 = []
for a in AX:
    for side in ("work", "preference"):
        col = "work_sensation_intensity" if (a == "intensity" and side == "work") else f"{side}_{a}"
        k = old[f"known_{col}"].to_numpy()
        V[f"{side}_{a}"] = np.where(k > .5, old[col].to_numpy() / np.where(k > 0, k, 1), np.nan)
    E25.append(a)
for s in ("author_expertise", "author_engagement"):
    k = old[f"known_{s}"].to_numpy()
    V[s] = np.where(k > .5, old[s].to_numpy() / np.where(k > 0, k, 1), np.nan)
gen = [c for c in old.columns if c.startswith("genre_")]
genre = old[gen].idxmax(axis=1).where(old.known_work_genre > .5)
E25_missing = int(old.known_work_pace.isna().sum())

dense = (man.cohort == "dense").to_numpy()

def icc1(y, g):
    y = np.asarray(y, float); _, g = np.unique(g, return_inverse=True)
    n = np.bincount(g).astype(float); k, N = len(n), n.sum()
    s = np.bincount(g, y); q = np.bincount(g, y * y)
    return n, s, q

def from_stats(n, s, q):
    k = n.shape[-1]; N = n.sum(-1); G = (s * s / n).sum(-1)
    msb = np.clip(G - s.sum(-1) ** 2 / N, 0, None) / (k - 1); msw = np.clip(q.sum(-1) - G, 0, None) / (N - k)
    n0 = (N - (n * n).sum(-1) / N) / (k - 1)
    with np.errstate(all="ignore"):
        return (msb - msw) / (msb + (n0 - 1) * msw)

def icc(values, groups, seed=1, B=2000):
    ok = np.isfinite(values)
    d = pd.DataFrame({"v": values[ok], "g": groups[ok]}).sample(frac=1, random_state=0)
    d = d[d.groupby("g").cumcount() < 50]
    d = d[d.groupby("g").v.transform("size") >= 2]
    k = d.g.nunique()
    if k < 2 or np.ptp(d.v) < 1e-12:
        return np.nan, np.nan, np.nan, k
    n, s, q = icc1(d.v, d.g.to_numpy())
    draws = np.random.default_rng(seed).integers(0, k, (B, k))
    est = from_stats(n[draws], s[draws], q[draws]); est = est[np.isfinite(est)]
    lo = np.percentile(est, 2.5) if len(est) >= 20 else np.nan
    hi = np.percentile(est, 97.5) if len(est) >= 20 else np.nan
    return from_stats(n, s, q), lo, hi, k

def loo(v, g):
    s = pd.Series(v); gb = s.groupby(g)
    tot, cnt = gb.transform("sum"), gb.transform("count")
    return np.where((cnt > 1) & s.notna(), s - (tot - s) / (cnt - 1), np.nan)

def eta2(v, lab):
    d = pd.DataFrame({"v": v, "l": np.asarray(lab)}).dropna()
    sst = ((d.v - d.v.mean()) ** 2).sum()
    if sst < 1e-12 or d.l.nunique() < 2:
        return np.nan
    g = d.groupby("l").v.agg(["mean", "size"])
    return float((g["size"] * (g["mean"] - d.v.mean()) ** 2).sum() / sst)

users, items, stars = man.user.to_numpy()[dense], man.item.to_numpy()[dense], man.rating.to_numpy()[dense]

def cols(slug):
    old3 = slug in ("grounded_realism","violence_gore","franchise_continuity","vintage_era_style","humor_subtlety","adaptation_fidelity","emotional_sentimentality","irreverent_profanity","ending_optimism","disturbing_dread")
    return f"work_{slug}", f"preference_{slug}"

def metrics(w, p, B=2000, seed=1):
    wd, pd_ = w[dense], p[dense]
    wi = icc(wd, items, seed, B)
    r = loo(pd_, items)
    pi = icc(r, users, seed, B)
    return dict(work_n=int(np.isfinite(wd).sum()), pref_n=int(np.isfinite(pd_).sum()),
                work_cov=np.isfinite(wd).mean(), pref_cov=np.isfinite(pd_).mean(),
                work_icc=wi[0], work_icc_groups=wi[3], pref_icc=pi[0], pref_lo=pi[1], pref_hi=pi[2], pref_groups=pi[3],
                work_eta=eta2(wd, stars), pref_eta=eta2(pd_, stars))

KEEP = ["grounded_realism", "violence_gore", "franchise_continuity", "vintage_era_style"]
ACC = AX + KEEP

def corr(a, b, side):
    x, y = V[f"{side}_{a}"].to_numpy()[dense], V[f"{side}_{b}"].to_numpy()[dense]
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3 or x[ok].std() < 1e-12 or y[ok].std() < 1e-12:
        return n, np.nan
    return n, float(np.corrcoef(x[ok], y[ok])[0, 1])

def maxr(slug, others, min_n=100):
    best = (np.nan, None, None, None, None)
    for o in others:
        if o == slug: continue
        for side in ("work", "preference"):
            n, r = corr(slug, o, side)
            if n >= min_n and np.isfinite(r) and not abs(r) <= (abs(best[0]) if np.isfinite(best[0]) else -1):
                best = (r, o, side, n, abs(r))
    return best
