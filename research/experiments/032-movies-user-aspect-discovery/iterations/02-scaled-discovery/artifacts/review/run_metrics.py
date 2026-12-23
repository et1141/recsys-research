from score import *

rows = []
for s in SLUGS:
    m = metrics(V[f"work_{s}"].to_numpy(), V[f"preference_{s}"].to_numpy())
    r = maxr(s, ACC)
    m.update(slug=s, max_r=r[0], max_with=r[1], max_side=r[2], max_n=r[3])
    rows.append(m)
t = pd.DataFrame(rows).set_index("slug")
t.to_csv(REV / "metrics.csv", float_format="%.5g")
theirs = pd.read_csv(D / "artifacts/pilot/axes.csv").set_index("slug")
m = {"work_cov":"work_coverage","pref_cov":"preference_coverage","work_icc":"work_item_icc","pref_icc":"preference_viewer_icc","pref_lo":"preference_viewer_icc_lo","work_eta":"work_star_eta2","pref_eta":"preference_star_eta2","pref_groups":"preference_viewer_icc_groups"}
for a, b in m.items():
    diff = (t[a] - theirs.loc[t.index, b]).abs()
    print(a, "maxdiff", diff.max(), diff.idxmax() if diff.notna().any() else None, "nan mismatch", int((t[a].isna() != theirs.loc[t.index, b].isna()).sum()))
print("max_r diff", (t.max_r.abs() - theirs.loc[t.index, "max_abs_r_accepted"]).abs().max())
# gates and near-thresholds
def g(x):
    return dict(cov=max(x.work_cov, x.pref_cov) >= .05, sig=bool(x.work_icc >= .3 or x.pref_lo > 0), star=bool(x.work_eta < .35 and x.pref_eta < .35), red=not (abs(x.max_r) >= .7))
for s, x in t.iterrows():
    gg = g(x); fail = [k for k, v in gg.items() if not v]
    near = []
    for nm, v, th in [("work_cov", x.work_cov, .05), ("pref_cov", x.pref_cov, .05), ("work_icc", x.work_icc, .3), ("pref_lo", x.pref_lo, 0), ("work_eta", x.work_eta, .35), ("pref_eta", x.pref_eta, .35), ("max|r|", abs(x.max_r), .7)]:
        if abs(v - th) <= .03: near.append(f"{nm}={v:.3f}")
    print(f"{s:24s} {theirs.decision[s]:9s} fail={fail} n={x.work_n}/{x.pref_n} grp={x.work_icc_groups}/{x.pref_groups} wicc={x.work_icc:.3f} picc={x.pref_icc:.3f} lo={x.pref_lo:.3f} eta={x.work_eta:.2f}/{x.pref_eta:.2f} r={x.max_r:.2f} {x.max_with} {x.max_side} {x.max_n} NEAR {near}")
print("E25 missing", E25_missing, "of", len(man), "dense missing", int(old.known_work_pace.isna().to_numpy()[dense].sum()))
print("multiwindow", sum(v > 1 for v in NWIN.values()))
# pref_lo seed sensitivity for margin cases
for s, x in t.iterrows():
    if x.work_icc < .33 or abs(x.pref_lo) < .03:
        los = [metrics(V[f"work_{s}"].to_numpy(), V[f"preference_{s}"].to_numpy(), 2000, k)["pref_lo"] for k in (2,3,4)]
        print("seed lo", s, round(x.work_icc,3), [round(v,3) for v in los])
