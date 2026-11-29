---
method: LightGCN with profile regularization
experiments:
  - "[[006-lightgcn-profile-baseline]]"
  - "[[010-jev-profile-training]]"
  - "[[011-neighbour-selection]]"
profile_source: "[[002-pemf-cd-text-similarity]]"
wandb: https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/workspace
---

# LightGCN with user profiles

LightGCN learns from interactions. Our extra penalty pulls users towards their profile neighbours. Profiles choose neighbours; learned recommendation vectors produce scores.

## Method

Build the user–item graph $A$ from training interactions. Propagate initial user and item vectors through degree-normalized edges:

$$
\hat A=D^{-1/2}AD^{-1/2},\qquad E^{(\ell+1)}=\hat A E^{(\ell)}.
$$

Average layers, including the initial vectors, then score each pair:

$$
z_x=\frac{1}{L+1}\sum_{\ell=0}^{L}e_x^{(\ell)},\qquad \hat y_{ui}=z_u^\top z_i.
$$

Build profile $p_u$ once: encode training reviews with frozen MiniLM, normalize each vector, average per user, then normalize again. Profiles and neighbours stay fixed during training, validation and test. Recommendation vectors keep learning.

Originally, select up to 20 other users with positive profile cosine similarity. Normalize their weights:

$$
c_{uv}=\cos(p_u,p_v),\qquad S_{uv}=\frac{c_{uv}}{\sum_{j\in N(u)}c_{uj}}.
$$

Train with BPR ranking loss, sampled L2 regularization, and our profile penalty:

$$
\mathcal L=\mathcal L_{\mathrm{BPR}}+\lambda_2 R_{\mathrm{ego}}
+\frac{\lambda_p}{|Q|}\sum_{u\in Q}
\left\|z_u-\sum_{v\in N(u)}S_{uv}z_v\right\|_2^2.
$$

$Q$ contains unique batch users with neighbours; an empty $Q$ gives zero profile loss. $R_{\mathrm{ego}}$ averages the sum of squared initial-vector norms per sampled user/positive-item/negative-item triple. The profile penalty acts on **final vectors**, with gradients through both users and neighbours. It compares each user with their **weighted mean**, not each neighbour separately.

## Variants

- **006:** baseline, real profiles, shuffled profiles, and top-20 filtered by cosine >= 0.7. Historical defaults: 3 layers, 64 dimensions, $\lambda_2=10^{-4}$, $\lambda_p=0.01$.
- **011:** shared MF/LightGCN builder: top-K, all users above a threshold, or both; cosine or equal weights. Implemented and reviewed; training pending.
- **010:** JEV-extracted profiles; feature aggregation still undecided.
- **Later:** mean versus pairwise penalties; Euclidean versus cosine losses. Keep the graph fixed and tune $\lambda_p$ separately on validation data.

In 006, real profiles improved test NDCG@10 by 5.25% over baseline in one seed. This is initial evidence, not a robustness or novelty claim. See [[006-lightgcn-profile-baseline/report|006 results]].

[W&B workspace](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/workspace): filter `experiment_id = 006-lightgcn-profile-baseline` for five historical runs. Compare matching datasets, splits and protocols. No dedicated comparison report yet.

[LightGCN paper](https://arxiv.org/abs/2002.02126) · [Code and commands](../../docs/training.md#shared-profile-graphs)
