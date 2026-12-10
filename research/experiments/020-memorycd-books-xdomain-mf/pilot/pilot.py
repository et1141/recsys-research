"""Quick pilot for 020: BPR-MF on MemoryCD Books 5-core with a neighbour penalty from
cross-domain v2 user profiles. Exploratory, outside the shared runner (researcher asked
for a quick pilot, 2026-12-10). Same penalty as recsysup ProfileBPR:
loss = BPR + l2 * ||batch emb||^2 + lam * mean_u ||e_u - sum_v w_uv e_v||^2.

usage: python pilot.py <memorycd users.jsonl.gz> <v2.slim.jsonl.gz> <out.json>
"""
import gzip, hashlib, json, sys, time
from collections import Counter

import numpy as np
import torch

SRC, V2, OUT = sys.argv[1:4]
T = "Books"
LEVELS = {
    **{f: ["indifferent", "minor", "moderate", "major", "decisive"] for f in
       ["price_value", "quality_reliability", "convenience", "aesthetics_image", "sensory_comfort",
        "enjoyment", "learning_depth", "health_sustainability"]},
    "exploration": ["strongly_familiar", "leans_familiar", "balanced", "leans_novel", "strongly_novel"],
    "expertise": ["novice", "casual", "competent", "enthusiast", "expert"],
    "criticality": ["very_lenient", "lenient", "balanced", "demanding", "very_demanding"],
    "risk_caution": ["carefree", "low", "moderate", "high", "very_high"],
    "usage_intensity": ["light", "regular", "heavy", "professional"],
}
UF = list(LEVELS)
K_NEIGH, K_SHRINK, LEN_FULL, W_OTHERS = 20, 2.0, 50, 0.25
DIM, BATCH, MAX_EP, EVAL_EVERY, PATIENCE = 64, 1024, 300, 5, 4
torch.set_num_threads(4)

# ---------------- data: Books 5-core, leave-last-two ----------------
users = [json.loads(l) for l in gzip.open(SRC, "rt") if l.strip()]
latest = {}
for u in users:
    for r in u["interactions"][T]:
        k = (u["user_id"], r["parent_asin"])
        latest[k] = max(latest.get(k, 0), int(r["timestamp"]))
P = set(latest)
while True:
    uc, ic = Counter(a for a, _ in P), Counter(b for _, b in P)
    Q = {(a, b) for a, b in P if uc[a] >= 5 and ic[b] >= 5}
    if Q == P:
        break
    P = Q
U = sorted({a for a, _ in P}); I = sorted({b for _, b in P})
ui, ii = {u: n for n, u in enumerate(U)}, {i: n for n, i in enumerate(I)}
tie = lambda u, i: hashlib.sha256(f"0:{u}:{i}".encode()).hexdigest()
seq = {}
for (u, i) in P:
    seq.setdefault(u, []).append((latest[(u, i)], tie(u, i), i))
train, valid, test, valid_time = [], {}, {}, {}
for u, s in seq.items():
    s.sort()
    test[ui[u]], valid[ui[u]] = ii[s[-1][2]], ii[s[-2][2]]
    valid_time[u] = s[-2][0]
    train += [(ui[u], ii[i]) for _, _, i in s[:-2]]
nU, nI = len(U), len(I)
train = np.array(train)
print(f"users {nU} items {nI} train {len(train)}", flush=True)

# ---------------- profiles from v2 features ----------------
v2 = {}
with gzip.open(V2, "rt") as f:
    for line in f:
        r = json.loads(line)
        v2[r["case_id"]] = r["p"]
rows = []  # (user, domain, weights[13], scores[13])
for u in users:
    uid = u["user_id"]
    if uid not in valid_time:
        continue
    for sd, rs in u["interactions"].items():
        for n, r in enumerate(rs):
            p = v2.get(f"{uid}:{sd}:{n}")
            if p is None or int(r["timestamp"]) >= valid_time[uid]:
                continue  # no features, or not strictly before the user's Books VALID time
            if sd == T and (uid, r["parent_asin"]) not in P:
                continue
            words = len(((r.get("title") or "") + " " + (r.get("text") or "")).split())
            w_rev = min(1.0, words / LEN_FULL) * (1 - (1 - W_OTHERS) * p["usage_context"].get("for_others", 0.0))
            s, w = [], []
            for fld, lv in LEVELS.items():
                pr = np.array([p[fld].get(l, 0.0) for l in lv])
                s.append(pr @ (np.arange(len(lv)) / (len(lv) - 1)) / max(pr.sum(), 1e-9))
                w.append((1 - p[fld].get("unknown", 0.0)) * w_rev)
            rows.append((uid, sd, np.array(w), np.array(s)))


def profiles(domains):
    sel = [r for r in rows if r[1] in domains]
    # centre each field within domain (weighted mean over all selected reviews)
    mean = {}
    for d in domains:
        W = np.array([r[2] for r in sel if r[1] == d]); S = np.array([r[3] for r in sel if r[1] == d])
        if len(W):
            mean[d] = (W * S).sum(0) / np.maximum(W.sum(0), 1e-9)
    num, den = np.zeros((nU, len(UF))), np.zeros((nU, len(UF)))
    n_rev = np.zeros(nU, int)
    for uid, d, w, s in sel:
        num[ui[uid]] += w * (s - mean[d]); den[ui[uid]] += w; n_rev[ui[uid]] += 1
    prof = num / (den + K_SHRINK)
    ev = n_rev > 0
    z = np.zeros_like(prof)
    z[ev] = (prof[ev] - prof[ev].mean(0)) / (prof[ev].std(0) + 1e-9)
    return z, ev, n_rev


def graph(z, ev, shuffle_seed=None):
    z = z.copy()
    if shuffle_seed is not None:
        idx = np.flatnonzero(ev)
        z[idx] = z[np.random.default_rng(shuffle_seed).permutation(idx)]
    n = np.linalg.norm(z, axis=1, keepdims=True); x = z / np.maximum(n, 1e-12)
    sim = x @ x.T
    sim[~ev] = -np.inf; sim[:, ~ev] = -np.inf; np.fill_diagonal(sim, -np.inf)
    ind = np.argsort(-sim, axis=1)[:, :K_NEIGH]
    w = np.take_along_axis(sim, ind, 1)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    s = w.sum(1, keepdims=True)
    w = np.divide(w, s, out=np.zeros_like(w), where=s > 0)
    return torch.tensor(ind), torch.tensor(w, dtype=torch.float32)


SOURCES = [d for d in ["Beauty_and_Personal_Care", "Electronics", "Home_and_Kitchen"]]
zx, evx, nx = profiles(SOURCES)
zb, evb, nb = profiles([T])
print(f"xdomain: users with evidence {evx.sum()}/{nU}, reviews/user median {int(np.median(nx))}; "
      f"books: {evb.sum()}/{nU}, median {int(np.median(nb))}", flush=True)

# ---------------- BPR-MF ----------------
train_pos = [set() for _ in range(nU)]
for u, i in train:
    train_pos[u].add(i)


def evaluate(E_u, E_i, target, extra_mask=None, k=10):
    S = (E_u @ E_i.T).numpy()
    for u in range(nU):
        S[u, list(train_pos[u])] = -np.inf
        if extra_mask is not None:
            S[u, extra_mask[u]] = -np.inf
    t = np.array([target[u] for u in range(nU)])
    rank = (S > S[np.arange(nU), t][:, None]).sum(1)
    ndcg = np.where(rank < k, 1 / np.log2(rank + 2), 0.0)
    return ndcg, (rank < k).astype(float)


def fit(lr, l2, lam, g, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Eu = torch.nn.Parameter(torch.randn(nU, DIM) * 0.01); Ei = torch.nn.Parameter(torch.randn(nI, DIM) * 0.01)
    opt = torch.optim.Adam([Eu, Ei], lr=lr)
    best, best_state, bad, best_ep = -1, None, 0, 0
    for ep in range(1, MAX_EP + 1):
        perm = rng.permutation(len(train))
        for b in range(0, len(perm), BATCH):
            bt = train[perm[b:b + BATCH]]
            u = torch.tensor(bt[:, 0]); i = torch.tensor(bt[:, 1])
            j = torch.tensor(rng.integers(0, nI, len(bt)))  # uniform negatives (as RecBole uniform)
            eu, ei, ej = Eu[u], Ei[i], Ei[j]
            loss = -torch.nn.functional.logsigmoid((eu * ei).sum(1) - (eu * ej).sum(1)).mean()
            loss = loss + l2 * (eu.square().sum(1) + ei.square().sum(1) + ej.square().sum(1)).mean()
            if lam > 0:
                uu = torch.unique(u)
                uu = uu[g[1][uu].sum(1) > 0]
                if len(uu):
                    m = (Eu[g[0][uu]] * g[1][uu][:, :, None]).sum(1)
                    loss = loss + lam * (Eu[uu] - m).square().sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % EVAL_EVERY == 0:
            with torch.no_grad():
                v = evaluate(Eu.detach(), Ei.detach(), valid)[0].mean()
            if v > best:
                best, bad, best_ep = v, 0, ep
                best_state = (Eu.detach().clone(), Ei.detach().clone())
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    Eu_b, Ei_b = best_state
    with torch.no_grad():
        mask = {u: [valid[u]] for u in range(nU)}  # valid item is not a TEST candidate
        tn, th = evaluate(Eu_b, Ei_b, test, mask)
    return dict(valid_ndcg=float(best), best_epoch=best_ep, test_ndcg=tn, test_hr=th)


t0 = time.time()
empty = (torch.zeros(nU, K_NEIGH, dtype=torch.long), torch.zeros(nU, K_NEIGH))
G = {"xdomain": graph(zx, evx), "books_v2": graph(zb, evb)}
log = {"n_users": nU, "n_items": nI, "n_train": int(len(train)),
       "xdomain_users_with_evidence": int(evx.sum()), "books_users_with_evidence": int(evb.sum())}

# 1. tune baseline (lr, l2) on VALID, seed 0
grid = [(lr, l2) for lr in (1e-3, 3e-3) for l2 in (0.0, 1e-4, 1e-3)]
base_res = {f"{lr}|{l2}": fit(lr, l2, 0.0, empty, 0)["valid_ndcg"] for lr, l2 in grid}
lr, l2 = map(float, max(base_res, key=base_res.get).split("|"))
print(f"baseline grid {base_res} -> lr {lr} l2 {l2} ({time.time()-t0:.0f}s)", flush=True)
log["baseline_grid_valid"] = base_res; log["lr"], log["l2"] = lr, l2

# 2. tune lambda per profile on VALID, seed 0 (shuffle uses the xdomain lambda grid too)
LAMS = (0.01, 0.1, 1.0)
lam_best = {}
for name, g in [("xdomain", G["xdomain"]), ("xdomain+shuffle", graph(zx, evx, shuffle_seed=0)),
                ("books_v2", G["books_v2"])]:
    res = {lam: fit(lr, l2, lam, g, 0)["valid_ndcg"] for lam in LAMS}
    lam_best[name] = max(res, key=res.get)
    log[f"lambda_grid_valid/{name}"] = {str(k): v for k, v in res.items()}
    print(f"{name} lambda grid {res} -> {lam_best[name]} ({time.time()-t0:.0f}s)", flush=True)

# 3. final: 3 seeds, TEST once per variant and seed
final = {}
for seed in (0, 1, 42):
    variants = {"mf": (0.0, empty), "mf+xdomain": (lam_best["xdomain"], G["xdomain"]),
                "mf+xdomain+shuffle": (lam_best["xdomain+shuffle"], graph(zx, evx, shuffle_seed=seed)),
                "mf+books_v2": (lam_best["books_v2"], G["books_v2"])}
    for name, (lam, g) in variants.items():
        r = fit(lr, l2, lam, g, seed)
        final.setdefault(name, []).append(r)
        print(f"seed {seed} {name} lam {lam}: valid {r['valid_ndcg']:.4f} test ndcg@10 "
              f"{r['test_ndcg'].mean():.4f} hr@10 {r['test_hr'].mean():.4f} ep {r['best_epoch']}", flush=True)

# 4. summary + paired user bootstrap on seed-averaged per-user TEST NDCG@10
per_user = {k: np.mean([r["test_ndcg"] for r in v], 0) for k, v in final.items()}
rng = np.random.default_rng(0)
B = rng.integers(0, nU, (2000, nU))
summary = {}
for k, v in final.items():
    summary[k] = {"test_ndcg@10": float(per_user[k].mean()),
                  "test_hr@10": float(np.mean([r["test_hr"].mean() for r in v])),
                  "test_ndcg@10_per_seed": [float(r["test_ndcg"].mean()) for r in v],
                  "valid_ndcg@10_per_seed": [r["valid_ndcg"] for r in v],
                  "best_epoch_per_seed": [r["best_epoch"] for r in v]}
pairs = [("mf+xdomain", "mf+xdomain+shuffle"), ("mf+xdomain", "mf"), ("mf+books_v2", "mf"),
         ("mf+xdomain+shuffle", "mf")]
for a, b in pairs:
    d = per_user[a] - per_user[b]
    bs = d[B].mean(1)
    summary[f"{a} - {b}"] = {"delta": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}
log["lambda"] = lam_best; log["summary"] = summary; log["seconds"] = time.time() - t0
json.dump(log, open(OUT, "w"), indent=1)
print(json.dumps(summary, indent=1))
