"""Analyze Clef-Flash product-benefit features extracted for MemoryCD Electronics.

Usage (from the repository root; matplotlib and scipy are not project dependencies):

    uv run --with matplotlib --with scipy python \
        research/experiments/015-user-product-profiles/analysis-electronics/analyze.py \
        --results <exp015>/artifacts/electronics-flash-benefits12-v1-results/results-slim.jsonl \
        --source  <exp015>/artifacts/memorycd-products-20261207/sources/Electronics.jsonl.gz

Writes figures (PDF + PNG) and stats.json beside this script.
"""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

OUT = Path(__file__).parent
F = ["monetary_economy", "time_saving", "ease_of_use", "effectiveness_reliability", "durability",
     "aesthetics", "sensory_pleasure", "entertainment", "novelty_discovery", "knowledge_growth",
     "environmental_responsibility", "prestige_image"]
NAMES = dict(zip(F, ["Monetary economy", "Time saving", "Ease of use", "Effectiveness & reliability",
                     "Durability", "Aesthetics", "Sensory pleasure", "Entertainment",
                     "Novelty & discovery", "Knowledge & growth", "Environmental resp.",
                     "Prestige & image"]))
OPTS = ["none", "low", "moderate", "high", "unknown", "not_applicable"]

# Palette: one blue ramp for ordered degree levels, neutral greys for missingness,
# blue <-> red with a grey midpoint for signed correlations.
BLUE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
DIVERGING = LinearSegmentedColormap.from_list(
    "bgr", ["#1757ac", "#519ced", "#efefef", "#f07a7b", "#b82e2f"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f4f8fd"] + BLUE)

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "hatch.color": "#b5b5b5", "hatch.linewidth": 0.6, "savefig.bbox": "tight", "savefig.dpi": 220,
})


def load(results_path, source_path):
    rows = [json.loads(line) for line in open(results_path)]
    ids = [r["product_id"] for r in rows]
    assert len(set(ids)) == len(ids), "duplicate product ids"
    probs = np.array([[[r["p"][f][o] for o in OPTS] for f in F] for r in rows])  # N x 12 x 6
    meta = {}
    with gzip.open(source_path, "rt") as fh:
        for line in fh:
            m = json.loads(line)
            meta[m["parent_asin"]] = m
    ms = [meta[i] for i in ids]
    cats = [m.get("categories") or [] for m in ms]
    df = pd.DataFrame({
        "id": ids,
        "title": [m.get("title") or "" for m in ms],
        "tokens": [r["input_tokens"] for r in rows],
        # Customer feedback fields: removed from model input, used only as external reference.
        "avg_rating": [m.get("average_rating") for m in ms],
        "n_ratings": [m.get("rating_number") for m in ms],
        "price": pd.to_numeric(pd.Series([m.get("price") for m in ms]), errors="coerce"),
        "cat3": [c[2] if len(c) > 2 else "(none)" for c in cats],
        "leaf": [" > ".join(c) if c else "(none)" for c in cats],
        "text_words": [len(" ".join(m.get("description") or []).split())
                       + len(" ".join(m.get("features") or []).split()) for m in ms],
    })
    return df, probs


def scores(probs):
    """Unconditional expected degree in [0, 1]: none/unknown/N/A contribute 0.

    This is what a naive weighted-sum ranker consumes. The conditional degree
    (renormalized over the four degree options) is reported for robustness.
    """
    levels = np.array([0, 1, 2, 3]) / 3
    uncond = (probs[:, :, :4] * levels).sum(2)
    cond = uncond / np.clip(probs[:, :, :4].sum(2), 1e-9, None)
    return uncond, cond


def heldout_r2(values, groups, seed=0, folds=2):
    """Share of feature variance predicted by category means fitted on other products."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, len(values))
    pred = np.empty_like(values)
    for k in range(folds):
        train = pd.DataFrame(values[fold != k]).groupby(groups[fold != k]).mean()
        test = pd.DataFrame({"g": groups[fold == k]})
        p = train.reindex(test.g).to_numpy()
        fallback = values[fold != k].mean(0)
        pred[fold == k] = np.where(np.isnan(p), fallback, p)
    return 1 - ((values - pred) ** 2).sum(0) / ((values - values.mean(0)) ** 2).sum(0)


def within_group_spearman(x, y, groups):
    """Spearman correlation after removing between-group differences (ranks centered per group)."""
    d = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float), "g": groups}).dropna()
    d = d[d.g != "(none)"]
    d = d[d.groupby("g")["x"].transform("size") >= 2]
    # Percentile ranks centered per group: each group contributes on the same scale.
    xr = d.groupby("g")["x"].rank(pct=True)
    yr = d.groupby("g")["y"].rank(pct=True)
    xr, yr = xr - xr.groupby(d.g).transform("mean"), yr - yr.groupby(d.g).transform("mean")
    return float(np.corrcoef(xr, yr)[0, 1]), len(d)


def within_group_corr_matrix(values, groups):
    """Spearman-type correlation between features after removing group means of percentile ranks."""
    d = pd.DataFrame(values)
    keep = (groups != "(none)")
    d, g = d[keep], groups[keep]
    r = d.groupby(g).rank(pct=True)
    r = r - r.groupby(g).transform("mean")
    return np.corrcoef(r.to_numpy().T)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def fig_answers(probs):
    """Fig. 1: most probable answer per feature, share of products."""
    lab = probs.argmax(2)
    share = np.stack([(lab == k).mean(0) for k in range(6)], 1) * 100  # 12 x 6
    order = np.argsort(share[:, 5])  # most applicable at the top
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    colors = [BLUE[0], BLUE[1], BLUE[2], BLUE[4], "#8c8c8c", "#e3e3e3"]
    labels = ["none", "low", "moderate", "high", "unknown", "not applicable"]
    y = np.arange(len(F))[::-1]
    for row, j in zip(y, order):
        left = 0
        for k in range(6):
            w = share[j, k]
            if w <= 0:
                continue
            ax.barh(row, w, left=left, height=0.72, color=colors[k], edgecolor="white", linewidth=1.2,
                    hatch="////" if k == 5 else None, label=labels[k] if row == y[0] else None)
            if w >= 4.5:
                ax.text(left + w / 2, row, f"{w:.0f}", ha="center", va="center", fontsize=6.8,
                        color="white" if k in (3, 4) or (k == 2) else INK)
            left += w
    ax.set_yticks(y, [NAMES[F[j]] for j in order])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Products (%) by most probable answer")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=7.5,
              handlelength=1.2, columnspacing=1.0)
    save(fig, "fig1_answer_distribution")
    return {F[j]: dict(zip(OPTS, np.round(share[j], 2).tolist())) for j in range(len(F))}


def fig_categories(u, df, r2):
    """Fig. 2: mean feature score for frequent, contrasting subcategories."""
    cats = ["Headphones & Earbuds", "Portable Speakers & Docks", "Televisions", "Digital Cameras",
            "Smartwatches", "Computers & Tablets", "Networking Products", "Data Storage",
            "Power Strips & Surge Protectors", "Cord Management", "Cases"]
    d = pd.DataFrame(u, columns=F)
    d["cat3"] = df.cat3.values
    counts = d.cat3.value_counts()
    m = d[d.cat3.isin(cats)].groupby("cat3")[F].mean().loc[cats]
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    im = ax.imshow(m.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=0.7, aspect="auto")
    for i in range(len(cats)):
        for j in range(len(F)):
            v = m.iat[i, j]
            ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=6.8,
                    color="white" if v > 0.42 else INK)
    ax.set_yticks(range(len(cats)), [f"{c} ({counts[c]:,})" for c in cats])
    ax.set_xticks(range(len(F)), [NAMES[f] for f in F], rotation=40, ha="right",
                  rotation_mode="anchor")
    for j in range(len(F)):
        ax.text(j, -0.85, f"{r2[j]:.2f}", ha="center", va="center", fontsize=7.2, color=INK,
                fontweight="bold" if r2[j] >= 0.5 else "normal")
    ax.text(-0.6, -0.85, "Held-out R² of subcategory means (all 137 subcategories)", ha="right",
            va="center", fontsize=7.2, color=INK2)
    ax.set_ylim(len(cats) - 0.5, -1.25)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cb.set_label("Mean expected degree (0 = none/unknown/N/A, 1 = high)", fontsize=7.5)
    cb.outline.set_visible(False)
    save(fig, "fig2_category_profiles")
    return m.round(3).to_dict(orient="index")


def fig_drivers(rho, n):
    """Fig. 3: within-category Spearman correlation with metadata the model saw or did not see."""
    cols = [f"Price\n(model input)\nn={n['price']:,}", f"Text length\n(model input)\nn={n['text_words']:,}",
            f"Customer rating\n(not in input)\nn={n['avg_rating']:,}"]
    mat = np.array([[rho[f][k] for k in ("price", "text_words", "avg_rating")] for f in F])
    fig, ax = plt.subplots(figsize=(4.3, 4.3))
    im = ax.imshow(mat, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    for i in range(len(F)):
        for j in range(3):
            v = mat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.2,
                    color="white" if abs(v) > 0.5 else INK)
    ax.set_yticks(range(len(F)), [NAMES[f] for f in F])
    ax.set_xticks(range(3), cols, fontsize=7.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("Within-category Spearman ρ", fontsize=7.5)
    cb.outline.set_visible(False)
    save(fig, "fig3_what_scores_track")
    return mat


def fig_redundancy(u, groups):
    """Fig. 4: correlation between feature scores. Lower triangle: all products.
    Upper triangle: within leaf category (category means of percentile ranks removed)."""
    c = pd.DataFrame(u, columns=F).corr(method="spearman").to_numpy()
    w = within_group_corr_matrix(u, groups)
    order = leaves_list(linkage(squareform(1 - c, checks=False), "average"))
    c, w = c[np.ix_(order, order)], w[np.ix_(order, order)]
    names = [NAMES[F[i]] for i in order]
    m = np.where(np.tril(np.ones_like(c, bool), k=-1), c, w)
    np.fill_diagonal(m, np.nan)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(np.ma.masked_invalid(m), cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(len(F)):
        for j in range(len(F)):
            if i == j:
                continue
            v = m[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-.", "−."), ha="center",
                    va="center", fontsize=6.2, color="white" if abs(v) > 0.6 else INK)
    ax.plot([-0.5, len(F) - 0.5], [-0.5, len(F) - 0.5], color=INK2, lw=0.8)
    ax.set_title("Above diagonal: within category  ·  below diagonal: all products",
                 fontsize=8, color=INK2, loc="left", pad=8)
    ax.set_yticks(range(len(F)), names)
    ax.set_xticks(range(len(F)), names, rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
    cb.set_label("Spearman ρ", fontsize=7.5)
    cb.outline.set_visible(False)
    save(fig, "fig4_feature_redundancy")
    return c, w, [F[i] for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--errors", help="optional errors-slim.jsonl, counted for coverage")
    a = ap.parse_args()

    df, probs = load(a.results, a.source)
    u, cond = scores(probs)
    stats = {"n_products": len(df), "score": "unconditional expected degree, (low+2*moderate+3*high)/3"}
    if a.errors:
        stats["n_failed"] = sum(1 for _ in open(a.errors))

    lab = probs.argmax(2)
    stats["answer_share_pct"] = fig_answers(probs)
    stats["mean_top_probability"] = dict(zip(F, probs.max(2).mean(0).round(3).tolist()))
    stats["normalized_entropy"] = dict(zip(F, (-(probs * np.log(probs + 1e-12)).sum(2)
                                               / np.log(6)).mean(0).round(3).tolist()))
    informative = (lab <= 3).sum(1)  # features whose most probable answer is a degree level
    stats["degree_features_per_product"] = {
        "median": float(np.median(informative)),
        "share_by_count": (pd.Series(informative).value_counts(normalize=True).sort_index()
                           .round(4).to_dict())}

    priced = df.price.notna().to_numpy()
    srt = np.sort(probs, 2)
    stats["top2_margin_below_0.05_share"] = dict(zip(F, ((srt[:, :, -1] - srt[:, :, -2]) < 0.05)
                                                     .mean(0).round(3).tolist()))
    na_win = probs[:, :, 5][lab == 5]
    stats["winning_na_probability_quantiles"] = dict(zip(
        ["p10", "p25", "p50", "p75", "p90"], np.quantile(na_win, [.1, .25, .5, .75, .9]).round(3).tolist()))
    stats["monetary"] = {
        "argmax_na_if_priced": float((lab[priced, 0] == 5).mean()),
        "price_present_share": float(priced.mean()),
        "argmax_unknown_if_priced": float((lab[priced, 0] == 4).mean()),
        "argmax_unknown_if_unpriced": float((lab[~priced, 0] == 4).mean()),
    }

    r2 = heldout_r2(u, df.cat3.to_numpy())
    r2_leaf = heldout_r2(u, df.leaf.to_numpy())
    stats["category_heldout_r2"] = {"cat3": dict(zip(F, r2.round(3).tolist())),
                                    "leaf": dict(zip(F, r2_leaf.round(3).tolist()))}
    stats["category_profiles"] = fig_categories(u, df, r2)

    # Monetary economy is "unknown" (score 0) by design when price is missing, and price presence
    # itself correlates with rating; so its correlations use priced products only.
    rho, nmax = {}, {}
    for j, f in enumerate(F):
        rho[f] = {}
        rows = priced if f == "monetary_economy" else np.ones(len(df), bool)
        for k in ("price", "text_words", "avg_rating", "n_ratings"):
            x = df[k].astype(float).to_numpy()[rows]
            rho[f][k], n = within_group_spearman(x, u[rows, j], df.leaf.to_numpy()[rows])
            rho[f][k + "_n"] = n
            rho[f][k + "_conditional"], _ = within_group_spearman(
                x, cond[rows, j], df.leaf.to_numpy()[rows])
            if f != "monetary_economy":
                nmax[k] = n
    stats["within_leaf_spearman"] = rho
    stats["within_leaf_spearman_note"] = "percentile ranks centered per leaf; monetary_economy on priced products only"
    stats["price_present_vs_rating_within_leaf"] = within_group_spearman(
        priced.astype(float), df.avg_rating.astype(float), df.leaf)[0]
    fig_drivers(rho, nmax)
    _, c_within, order = fig_redundancy(u, df.leaf.to_numpy())
    stats["within_leaf_feature_corr"] = pd.DataFrame(
        c_within, index=order, columns=order).round(3).to_dict()

    corr = pd.DataFrame(u, columns=F).corr(method="spearman").to_numpy()
    ev = np.linalg.eigvalsh(corr)[::-1]
    stats["participation_ratio_spearman"] = float(ev.sum() ** 2 / (ev ** 2).sum())
    stats["pc_variance_share"] = (ev / ev.sum()).round(3).tolist()
    sp = pd.DataFrame(u, columns=F).corr(method="spearman")
    stats["spearman_between_features"] = sp.round(3).to_dict()
    stats["spearman_between_features_conditional"] = (
        pd.DataFrame(cond, columns=F).corr(method="spearman").round(3).to_dict())

    hp = df[priced & (df.cat3 == "Headphones & Earbuds").to_numpy()].sort_values("price")
    stats["monetary_headphone_examples"] = [
        {"title": df.title[i][:70], "price": float(df.price[i]), "monetary_score": round(float(u[i, 0]), 3)}
        for i in list(hp.index[:3]) + list(hp.index[-3:])]
    stats["top_products"] = {f: [df.title[i][:90] for i in np.argsort(-u[:, j])[:5]]
                             for j, f in enumerate(F)}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
