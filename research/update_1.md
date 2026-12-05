Update for the meeting 16.11.2026

## LightGCN

add exp002's profile-based neighbour-mean penalty to final LightGCN user vectors:

$$
\mathcal{L}
= \mathcal{L}_{\mathrm{BPR}} + \lambda_2 R_{\mathrm{L2}}
+ \frac{\lambda_p}{|B_p|}\sum_{u\in B_p}
\left\|z_u-\sum_{v\in\mathcal{N}_p(u)}S_{uv}z_v\right\|_2^2.
$$

- $z_u=\frac{1}{K+1}\sum_{k=0}^{K}e_u^{(k)}$: final user vector after LightGCN propagation.
- $S_{uv}$: row-normalized positive cosine weights for the top-20 neighbours, from mean training-review embeddings.
- $B_p$: unique batch users with neighbours; the profile penalty is zero when this set is empty.
- $R_{\mathrm{L2}}$: sampled squared norms of initial user/item embeddings, divided by batch size; $\lambda_2=10^{-4}$, $\lambda_p=0.01$.
- K=3, # neighbours = 20, 
### How $S_{uv}$ is calculated? 
1. Encode each nonempty **training review** with frozen [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and L2-normalize its vector.
2. Average these vectors per user, then L2-normalize the mean to obtain text profile $p_u$. Validation/test reviews are excluded.
3. Calculate cosine similarity $c_{uv}=p_u^\top p_v$. Exclude the user itself and users without profiles. Keep up to 20 neighbours with the highest **positive** similarities; This defines $\mathcal{N}_p(u)$.
4. Normalize the selected similarities:

$$
S_{uv}=
\begin{cases}
\displaystyle\frac{c_{uv}}{\sum_{w\in\mathcal{N}_p(u)}c_{uw}},
& v\in\mathcal{N}_p(u),\\
0, & \text{otherwise}.
\end{cases}
$$

Profiles and $S$ are computed once and frozen throughout training. The **learned LightGCN vectors $z_u$ change; text profiles $p_u$ do not**. 

### Results 
Compare baseline, real profiles and shuffled profiles. Real profiles improved test NDCG@10 by **5.25% over baseline** and **4.27% over shuffle**.

| Variant                                                                                               | Test NDCG@10 | Test Recall@10 |
| ----------------------------------------------------------------------------------------------------- | -----------: | -------------: |
| [LightGCN](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/d65ee6ea)          |     0.031484 |       0.059007 |
| [Real profiles](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/5d180dec)     | **0.033137** |   **0.061356** |
| [Shuffled profiles](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/7f596bd7) |     0.031780 |       0.058787 |

  
### dynamic # users

#### eda
Raw cosine similarities across 406,500 selected edges: 
- mean **0.7307**, 
- median **0.7388**, 
- middle 50% **0.6836–0.7863**, 
- range **0.2573–0.9935**.

Filtering the existing top-20 by a cosine threshold (still capped at 20):

| Threshold     | Mean neighbours | Median neighbours | Users with no neighbours | Users with all 20 |
| ------------- | --------------: | ----------------: | -----------------------: | ----------------: |
| > 0 (current) |           20.00 |                20 |                    0.00% |           100.00% |
| ≥ 0.50        |           19.88 |                20 |                    0.13% |            99.02% |
| ≥ 0.60        |           18.80 |                20 |                    2.23% |            91.71% |
| ≥ 0.70        |           13.73 |                20 |                   17.05% |            61.80% |
| ≥ 0.75        |            8.81 |                 4 |                   37.06% |            35.69% |
| ≥ 0.80        |            3.74 |                 0 |                   64.93% |            12.66% |
| ≥ 0.85        |            0.70 |                 0 |                   89.07% |             1.36% |
| ≥ 0.90        |            0.04 |                 0 |                   98.69% |            0.005% |

#### Train with threshold 0.7

| Variant                                    | Test NDCG@10 | Test Recall@10 |
| ------------------------------------------ | -----------: | -------------: |
| LightGCN baseline                          |     0.031484 |       0.059007 |
| Real profiles, no additional threshold     | **0.033137** |   **0.061356** |
| Real profiles, cosine >= 0.7               |     0.032192 |       0.059785 |
| Shuffled profiles, no additional threshold |     0.031780 |       0.058787 |
| Shuffled profiles, cosine >= 0.7           |     0.031320 |       0.058203 |

Threshold 0.7 reduced real-profile NDCG@10 by **2.85%**; it remains **2.25% above baseline**. One seed/permutation; final threshold-shuffle audit is pending.

## Amazon cross-domain analysis  
Repeat 006 on a movie dataset (planned).

### MemoryCD

| Subset                                                                                                      |    Rows | Purpose                                                        |
| ----------------------------------------------------------------------------------------------------------- | ------: | -------------------------------------------------------------- |
| [interactions](https://huggingface.co/datasets/WZDavid/MemoryCD/viewer/interactions/test)                   | 535,698 | Read, search and filter individual reviews                     |
| [products](https://huggingface.co/datasets/WZDavid/MemoryCD/viewer/products/test)                           | 481,333 | Product metadata for histories and saved evaluation candidates |
| [users](https://huggingface.co/datasets/WZDavid/MemoryCD/viewer/users/test)                                 |     323 | User activity counts and original ordering                     |
| [evaluation_windows](https://huggingface.co/datasets/WZDavid/MemoryCD/viewer/evaluation_windows/test)       |  15,504 | Time-axis and domain-axis test windows and memory boundaries   |
| [evaluation_candidates](https://huggingface.co/datasets/WZDavid/MemoryCD/viewer/evaluation_candidates/test) |  19,751 | Saved ranking/choice candidates, with source provenance        |
https://huggingface.co/datasets/WZDavid/MemoryCD

## jev

- Tested pretrained **OpenJev + DiffusionGemma 26B-A4B (4-bit NVFP4)** on Modal: one NVIDIA B200, 2 CPU cores, 32 GiB RAM; vLLM, 2,048-token context, one sequence, `samples=1`, `steps=1`, no reasoning generation. Live logs reported **17.08 GiB model memory**.
- For lab computers, [OpenJev documents at least 24 GB NVIDIA VRAM](https://github.com/razorback16/openjev#nvidia-gpu), with a GPU/driver compatible with NVFP4. This is upstream guidance, not our measured minimum; B200 is not established as necessary.
- Predefined preference questions return choices and probability distributions for a user profile, including `unknown` for missing evidence and `mixed` for conditional preferences.

**Illustrative review:** “I would pay extra for headphones that last. Price does not matter to me. These broke after a week.”

Questions and **expected choices, not outputs measured in our run**: “Does this user prioritize durability?” → `yes`; “Does this user prioritize low price?” → `no`; “Does this user prioritize ease of use?” → `unknown`. A complaint about durability can indicate that durability matters.

[Attempt details](experiments/008-diffusiongemma-profiles/report.md).
## Next steps 

### Pairwise
### CATN / MemoryCD / ... 
- [[zhao2020catn]]


sasrec zrobienie sasiedztwa poo predykcjach 
catn czy jest kod 
jev wyciagniecie cech // ceniact spokoj neurotyzm 
jak cechy przenosza sie miedzy domebami  // 