from score import *
import collections

key = json.loads((D / "artifacts/audit_key.json").read_text())
labels = []
for p in sorted((D / "artifacts/audit_labels").glob("*.json")):
    labels += json.loads(p.read_text())["labels"]
pos = {r: i for i, r in enumerate(man.review_id)}
truth = {l["review_id"]: {a["axis"]: a for a in l["axes"]} for l in labels}
print("audit reviews", len(truth), "key", len(key))
CUT = .4
def cls(x, side):
    return "unknown" if np.isnan(x) else "low" if x < -CUT else "high" if x > CUT else ("mid" if side == "work" else "either")

# audit rates, all 38 axes
rows = []
for s, c in SLUGS.items():
    for side in ("work", "preference"):
        P = [(truth[a].get(c, {}).get(side, "unknown"), cls(V[f"{side}_{s}"].iat[pos[key[a]["review_id"]]], side)) for a in truth]
        sil = [m for t, m in P if t == "unknown"]; sp = [(t, m) for t, m in P if t != "unknown"]
        both = [(t, m) for t, m in sp if m != "unknown"]
        rows.append(dict(slug=s, side=side, silent=len(sil), unsupported=np.mean([m != "unknown" for m in sil]), spoken=len(sp),
                         miss=np.mean([m == "unknown" for t, m in sp]) if sp else np.nan, both=len(both),
                         agree=np.mean([t == m for t, m in both]) if both else np.nan,
                         opposite=np.mean([{t, m} == {"low", "high"} for t, m in both]) if both else np.nan))
au = pd.DataFrame(rows); au.to_csv(REV / "audit.csv", index=False, float_format="%.4g")
th = pd.read_csv(D / "artifacts/pilot/audit.csv").set_index(["slug", "side"])
a2 = au.set_index(["slug", "side"])
for a, b in [("unsupported", "unsupported_rate"), ("miss", "miss_rate"), ("agree", "direction_agreement")]:
    d = (a2[a] - th.loc[a2.index, b]).abs()
    print("audit diff", a, d.max(), int((a2[a].isna() != th.loc[a2.index, b].isna()).sum()))

sel = pd.read_csv(D / "artifacts/pilot/selected.csv").slug.tolist()
print("\nselected audit rates (silent unsupported | spoken miss | both agree opposite)")
for s in sel:
    for side in ("work", "preference"):
        x = a2.loc[(s, side)]
        print(f"{s:20s} {side[:4]} {x.silent:.0f}:{x.unsupported:.2f} | {x.spoken:.0f}:{x.miss:.2f} | {x.both:.0f}:{x.agree:.2f} {x.opposite:.2f}")

ABSENT = ["informational_value", "music_prominence", "art_house_form", "slapstick", "faith_affirmation", "black_and_white",
          "nostalgia_attachment", "director_loyalty", "period_immersion", "foreign_authenticity", "star_driven"]
def low_info(s):
    opts, P = PROBS[f"work_{s}"]
    keep = [j for j, o in enumerate(opts) if o != "unknown"]
    known = 1 - P[:, opts.index("unknown")]
    arg = np.array(keep)[P[:, keep].argmax(1)]
    low = np.isin(arg, keep[:2])
    return opts, P, keep, known, arg, low
print("\nabsence: share of known work answers in two lowest; audit of model-stated low cases by annotator label")
out = []
for s, c in SLUGS.items():
    opts, P, keep, known, arg, low = low_info(s)
    st = known > .5
    share = low[st & dense].mean() if (st & dense).any() else np.nan
    cnt = collections.Counter()
    for a in truth:
        i = pos[key[a]["review_id"]]
        if st[i] and low[i]:
            cnt[truth[a].get(c, {}).get("work", "unknown")] += 1
    out.append(dict(slug=s, low_share=share, **{f"aud_{k}": cnt.get(k, 0) for k in ("low", "mid", "high", "unknown")}))
o = pd.DataFrame(out).set_index("slug"); o.to_csv(REV / "low_pole.csv", float_format="%.4g")
print(o.to_string(float_format="%.2f"))

print("\nrecompute gates with low work options as unknown")
for s in sel:
    if s not in ABSENT:
        continue
    opts, P, keep, known, arg, low = low_info(s)
    pref = V[f"preference_{s}"].to_numpy()
    scores = np.linspace(-1, 1, len(keep))
    k2 = P[:, keep[2:]].sum(1)
    w_mass = np.where(k2 > .5, (P[:, keep[2:]] @ scores[2:]) / np.where(k2 > 0, k2, 1), np.nan)
    w_arg = np.where(low, np.nan, V[f"work_{s}"].to_numpy())
    for name, w in (("mass", w_mass), ("argmax", w_arg)):
        V[f"work_{s}"], orig = w, V[f"work_{s}"].copy()
        m = metrics(w, pref)
        r = maxr(s, ACC)
        V[f"work_{s}"] = orig
        fail = [n for n, ok in (("cov", max(m["work_cov"], m["pref_cov"]) >= .05), ("sig", m["work_icc"] >= .3 or m["pref_lo"] > 0),
                ("star", m["work_eta"] < .35 and m["pref_eta"] < .35), ("red", not abs(r[0]) >= .7)) if not ok]
        print(f"{s:20s} {name:6s} wn={m['work_n']} wcov={m['work_cov']:.3f} pcov={m['pref_cov']:.3f} wicc={m['work_icc']:.3f} grp={m['work_icc_groups']} plo={m['pref_lo']:.3f} weta={m['work_eta']:.2f} r={r[0]:.2f} {r[1]} n={r[3]} fail={fail}")

# redundancy inside selected + accepted
print("\npairs among selected+accepted with |r|>=0.5 (n>=30), and low-n pairs")
al = sel + ACC
for i, a in enumerate(al):
    for b in al[i+1:]:
        if a not in sel and b not in sel: continue
        for side in ("work", "preference"):
            n, r = corr(a, b, side)
            if n >= 30 and abs(r) >= .55:
                print(f"{a} ~ {b} {side} r={r:.2f} n={n}")
print("\ncorr with author_expertise / engagement, genre eta2 (selected)")
for s in sel:
    res = []
    for side in ("work", "preference"):
        x = V[f"{side}_{s}"].to_numpy()[dense]
        res.append(f"{side[:4]}: genre_eta={eta2(x, genre.to_numpy()[dense]):.2f}")
        for q in ("author_expertise", "author_engagement"):
            y = V[q].to_numpy()[dense]; ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= 100 and x[ok].std() > 0:
                r = np.corrcoef(x[ok], y[ok])[0, 1]
                if abs(r) > .3: res.append(f"{q} r={r:.2f}")
    print(s, res)
