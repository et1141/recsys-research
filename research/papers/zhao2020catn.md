---
type: paper
citekey: zhao2020catn
title: "CATN: Cross-Domain Recommendation for Cold-Start Users via Aspect Transfer Network"
authors:
  - Cheng Zhao
  - Chenliang Li
  - Rong Xiao
  - Hongbo Deng
  - Aixin Sun
year: 2020
venue: SIGIR
doi: 10.1145/3397271.3401169
url: https://doi.org/10.1145/3397271.3401169
code: ""
local_files: []
experiments: []
aliases:
  - CATN
tags:
  - cross-domain
  - cold-start
  - review-based
status: skimmed
created_at: 2026-11-16 07:42
---

- **CATN** addresses the cross-domain cold-start problem 
- **Traditional approaches:** Learn user embeddings in both domains and train a mapping function between them.
- **CATN:** Instead of mapping whole embeddings, it extracts multiple **latent aspects** from reviews using CNNs, gating, and attention. It learns a **global aspect correlation matrix** to match preferences across domains and predict ratings.
- **Bidirectional training:** The model learns to transfer preferences in both directions (books → movies and movies → books).
- **Attention is used, but it's not a Transformer.**


