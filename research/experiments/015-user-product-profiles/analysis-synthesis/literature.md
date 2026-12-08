# Literature memo: explicit review-derived user features for (cross-domain) recommendation

Date: 2026-12-08. Scope: questions 1–5 of the research brief. Sources were checked through web search and abstract/full-text reads. "Unverified" means I could not confirm the claim against the primary source.

## TL;DR

- **Review-based recommenders have a weak empirical record.** Sachdeva & McAuley (SIGIR 2020) found that DeepCoNN, NARRE, MPCN and TransNets often do not beat a bias-only model or HFT once settings change. Masking reviews often changed performance only a little. Reviews helped most for cold (rarely rated) items and **worked better as a regularizer than as feature input**. Our neighbourhood-regularization setup is in the "regularizer" family, which is the setting where they saw benefit.
- **LLM natural-language (NL) profiles match strong baselines but do not beat them.** Ramos et al. (ACL 2024) report UPR at about MF/NeuMF level (for example, Amazon Movies nDCG@10 0.940 vs 0.941 for the best baseline). Their main contribution is *scrutability*, measured offline by editing profiles. TEARS (2024/25), LangPTune (2024/25) and CCBR (NeurIPS 2026) also report "competitive", not better, accuracy, plus controllability.
- **Gains from LLM profiles as side features (KAR, ONCE, RLMRec, LLMRec) come mostly from dense embeddings of the generated text.** These papers do not isolate whether explicit, interpretable fields carry the signal. No paper I found runs a shuffled-profile control. Our shuffled-profile result (+4.8% from shuffled profiles vs +10% from real ones) is therefore a methodological contribution.
- **Cross-domain review-based work (CATN, RC-DFM, MTNet/TMH) evaluates rating MSE on Amazon Books/Movies/Music.** CATN's gains are 1.4–6.6% relative MSE over weak-to-moderate baselines, with no bias-only, popularity or tuned-MF-on-target baseline and no ranking metric. Recent work suggests that text-embedding models are strong cold-start/training-free baselines (Kusano et al. 2025).
- **Interpretability can be evaluated offline without a user study.** Options: (a) counterfactual profile editing, with Coverage@k or a genre-flip success rate (Ramos, TEARS, LACE); (b) PN/PS necessity/sufficiency of explanation aspects (CountER); (c) evidence-grounded profile faithfulness and coverage checks (GISTBench); (d) LLM-as-judge, used with care.
- **Strongest designs:** a control ladder on the same reviews, stratification by user activity with cross-domain cold-start, and intervention tests. Details are in Section 4.

---

## 1. Prior work on explicit/interpretable attributes from reviews

### 1a. Pre-LLM review/aspect models

| Work | What is extracted | Reported claim | Source |
|---|---|---|---|
| EFM (Zhang et al., SIGIR 2014) | Phrase-level (feature, opinion, sentiment) via sentiment lexicon → explicit user-feature attention and item-feature quality matrices | Better top-K accuracy than baselines plus explanations (exact numbers not verified here) | https://doi.org/10.1145/2600428.2609579 |
| DeepCoNN (Zheng et al., WSDM 2017) | Dense CNN text features of user/item review documents | MSE gains over MF/HFT reported in paper | https://arxiv.org/abs/1701.04783 |
| TransNets (Catherine & Cohen, RecSys 2017) | DeepCoNN + regularization toward target-review representation (removes test-review leakage in DeepCoNN) | – | https://arxiv.org/abs/1704.02298 |
| MPCN (Tay et al., KDD 2018) | Pointer-based selection of important reviews | – | https://arxiv.org/abs/1801.09251 |
| NARRE (Chen et al., WWW 2018) | Review-level attention ("usefulness") | – | DOI 10.1145/3178876.3186070 (unverified link) |
| A3NCF (Cheng et al., IJCAI 2018) | Topic model aspects → aspect attention per user-item pair | – | https://www.ijcai.org/proceedings/2018/521 |
| ANR (Chin et al., CIKM 2018) | Learned latent aspects + aspect importance per user-item pair | – | https://doi.org/10.1145/3269206.3271810 |
| CARP (Li et al., SIGIR 2019) | Viewpoint–aspect "logic units" via capsules; explains likes/dislikes | "Substantial" gains on 7 datasets (abstract) | https://arxiv.org/abs/1907.00687 |

Note: the "aspects" in ANR, A3NCF, CARP and CATN are *latent*, learned end-to-end or from topic models. They are interpretable only by inspecting their nearest words. Only EFM-style models use an explicit, human-named vocabulary, which is close to our fixed questions.

### 1b. Reproducibility critiques

- **Sachdeva & McAuley 2020**, "How Useful are Reviews for Recommendation?" (SIGIR short): https://arxiv.org/abs/2005.12210. The study covers six Amazon categories plus BeerAdvocate, with 0-core and 5-core versions, and evaluates MSE. Findings:
  - A bias-only model is strong on 0-core Amazon.
  - HFT, which uses text as a regularizer, beats DeepCoNN, NARRE and MPCN on all 0-core datasets and is comparable on 5-core.
  - Masking reviews often changes performance only a little.
  - Text helps most for cold items.
  - Reported results are inconsistent across papers because numbers were copied under different preprocessing.
- **Ferrari Dacrema et al., RecSys 2019:** 6 of 7 reproducible neural top-N methods did not consistently beat tuned simple baselines: https://arxiv.org/abs/1907.06902. TOIS extension: 11 of 12 reproducible methods were beaten by simple methods: https://arxiv.org/abs/1911.07698.
- **Rendle et al. 2019**, "On the Difficulty of Evaluating Baselines": properly tuned MF beats many reported results on ML-10M/Netflix (https://arxiv.org/abs/1905.01395, not re-read).
- **Rendle et al. 2020**, "NCF vs MF Revisited": a dot-product MF outperforms a learned MLP similarity (https://arxiv.org/abs/2005.09683, not re-read).
- **Krichene & Rendle, KDD 2020**, "On Sampled Metrics for Item Recommendation": sampled metrics can reverse model rankings. Among the metrics studied, only AUC stays consistent. The authors advise avoiding sampled metrics: https://doi.org/10.1145/3394486.3403226, https://ijcai.org/proceedings/2021/651.

### 1c. LLM-era natural-language and attribute profiles

- **Radlinski et al., SIGIR 2022 (perspective):** proposes NL user profiles for transparency, scrutability and cross-system portability. No experiments: https://arxiv.org/abs/2205.09403.
- **Ramos et al., ACL 2024 (UPR):** https://arxiv.org/abs/2402.05810
  - Method: a Llama2/Mistral-7B model writes a profile of ≤200 tokens from reviews about each user's top-5 features. GPT-2 then predicts ratings from the profile text plus the item title, with no IDs.
  - Data and metrics: Amazon Movies&TV and TripAdvisor, warm-start 8:1:1 split. RMSE is slightly worse than the best baseline (0.941 vs 0.924). nDCG@10 is on par (0.940 vs 0.941) and is computed on rated test items only, a condensed list rather than full ranking.
  - Scrutability: an LLM adds a feature preference to 200 profiles, and Coverage@10 of items with that feature increases. Negative edits had only a small effect because of positive rating skew.
  - Human check: 5 students rated 50 profiles (fluency, informativeness, conciseness, relevance).
- **LACE (Mysore et al., SIGIR 2023):** a concept-value bottleneck. Users are a small set of human-readable concepts retrieved from an inventory. Evaluation: warm, cold and zero-shot setups on 6 datasets, simulated edits for controllability, and a user study: https://arxiv.org/abs/2304.04250.
- **TEARS (Penaloza et al., 2024/WWW 2025):** an LLM writes a text summary that is embedded and aligned with a black-box VAE embedding (optimal transport) and mixed by a convex combination. Reported (third-party summary, unverified): NDCG@100 of 0.444 vs 0.434 for RecVAE on ML-1M, and 99.7% success on a genre-flip edit task: https://arxiv.org/abs/2410.19302.
- **LangPTune (Gao, Zhou, Dai, Joachims, 2024/25):** trains the profile-generating LLM end-to-end on the recommendation objective. It beats zero-shot profiles and "matches" embedding-based recommenders. Interpretability is checked through GPT-4 simulation and a crowdworker study: https://arxiv.org/abs/2410.18870.
- **CCBR (Öncel et al., NeurIPS 2026):** text bottleneck user profiles inserted into collaborative filtering models. Competitive accuracy, beats TEARS on controllability through systematic interventions: https://arxiv.org/abs/2607.20938.
- **GenUP (Wongso et al., 2024/25):** NL profiles from check-ins, informed by personality theory, used for next-POI recommendation with an LLM. Reports Acc@1 gains and editable profiles: https://arxiv.org/abs/2410.20643.
- **KAR (Xi et al., RecSys 2024):** "factorization prompting" asks an LLM for user-preference reasoning and item facts. A hybrid-expert adaptor turns these into dense vectors added to any CTR model. Huawei A/B tests: +7% (news) and +1.7% (music); the abstract has no offline numbers: https://arxiv.org/abs/2306.10933.
- **ONCE (Liu et al., WSDM 2024):** GPT-3.5 generates user profiles and content summaries, and fine-tuned LLaMA serves as the encoder, for news recommendation. Up to 19.32% relative gain is reported: https://arxiv.org/abs/2305.06566.
- **RLMRec (Ren et al., WWW 2024):** LLM-generated user and item profiles are embedded and aligned with collaborative filtering embeddings (contrastive or generative), on a LightGCN-type backbone. The abstract gives no numbers: https://arxiv.org/abs/2310.15950.
- **LLMRec (Wei et al., WSDM 2024):** the LLM augments the graph with edges, item attributes and user profiles: https://arxiv.org/abs/2311.00423.
- **Common gap:** in KAR, ONCE, RLMRec and LLMRec the profile is embedded densely. None of them reports a field-level ablation or a shuffled-profile control. Their gains cannot be attributed to interpretable content.

### 1d. LLM attribute inference, personality and values

- **Staab et al., ICLR 2024:** LLMs infer personal attributes (location, income, sex and others) from Reddit text with up to 85% top-1 and 95% top-3 accuracy: https://arxiv.org/abs/2310.07298. This supports the feasibility of fixed-question extraction. It also raises a **privacy/ethics** point that the thesis should discuss.
- **Wang, Zuo, Li, Wu, KBS 213 (2021):** personality traits are inferred from text through predictive text embedding, transferred across domains, and fed to personality-boosted PMF. Five datasets, with reported improvements (abstract only; details unverified): https://researchr.org/publication/WangZLW21. Earlier work: Fernández-Tobías et al., UMUAI 2016, uses personality as a cross-domain bridge: https://doi.org/10.1007/s11257-016-9172-z.
- **Holbrook consumer value in recsys:** I found no recommender paper that operationalizes Holbrook's typology as user features. The closest is hedonic/utilitarian framing in an 80-person study on recommender acceptance (https://doi.org/10.1007/s10257-014-0269-9; content unverified). This is an open niche, but expect no direct prior results.

## 2. Cross-domain recommendation via reviews and aspects

- **CATN (Zhao et al., SIGIR 2020):** https://arxiv.org/abs/2005.10549, code https://github.com/AkiraZC/CATN (TensorFlow 1.10).
  - Data: Amazon (2018 version) Book→Movie, Movie→Music and Book→Music. Only interactions with review text are kept, with ≥10 interactions per user and ≥30 per item. There are 6,074, 2,782 and 1,705 overlapping users.
  - Split: 50% of overlapping users become cold-start in the target domain (30% test, 20% validation). Of the remaining 50%, a fraction η ∈ {100, 50, 20, 10, 5}% is used for training.
  - Model: M ∈ {3,5,7,9} latent aspects from a gated CNN over 500-word documents, plus "auxiliary reviews" from like-minded users.
  - Metric: **MSE only**, over 5 runs. CATN gets about 1.04–1.14 MSE vs best baseline about 1.12–1.17, a relative gain of 1.4–6.6% that shrinks as η falls (Book→Movie).
  - Baselines: CMF, EMCDR, CDLFM, DFM, R-DFM, ANR. No bias-only/global-mean baseline and no ranking evaluation.
- **RC-DFM (Fu et al., AAAI 2019):** an SDAE fuses ratings, reviews and item content, and an MLP maps user factors from source to target for cold-start users: https://ojs.aaai.org/index.php/AAAI/article/view/3773.
- **MTNet (Hu, Zhang, Yang, KDD DLD 2018) and TMH (WWW 2019):** a memory network over text plus a transfer network: https://njuhugn.github.io/pdf/mtnet-kdd18DLD.pdf, https://njuhugn.github.io/pdf/tmh-www19.pdf.
- **Surveys:** Zhu et al. CDR survey (https://arxiv.org/abs/2103.01696); Zang et al. (https://arxiv.org/abs/2108.03357); review-based recommendation survey 2024 (https://arxiv.org/abs/2405.05562).
- **LLM-era cross-domain recommendation:**
  - LLM4CDR (https://arxiv.org/abs/2411.19862): source-only prompts for cold-start. Reported to beat CDR baselines; this claim comes from search snippets and is unverified.
  - Domain-gap study (https://arxiv.org/abs/2503.07761): a single, closely related source domain works best.
  - Multi-TAP 2026: domain-relevant NL personas (https://arxiv.org/abs/2603.07086, unverified details).
  - Kusano et al. 2025 found **text embedding models outperform LLM rerankers** for training-free cold-start: https://arxiv.org/abs/2512.13001.
- **MemoryCD (Zhang et al., 2026):** Amazon Reviews 2023, lifelong cross-domain, LLM-memory benchmark: https://arxiv.org/abs/2603.25973.
  - A third-party description says the 323-user cross-domain cohort uses Beauty/Books/Electronics history to predict the last 3 **Home & Kitchen** interactions. This is unverified, but **check that our "Books→Electronics" framing matches the benchmark's actual protocol.**
- **Evaluation pitfalls to avoid:**
  1. MSE-only evaluation (CATN, RC-DFM) says little about top-N quality.
  2. Sampled ranking metrics (Krichene & Rendle 2020).
  3. Weak or untuned baselines (Rendle 2019; Dacrema 2019), including a missing bias-only/popularity baseline (Sachdeva & McAuley).
  4. Test-review leakage: DeepCoNN-style models use the target review at test time, which TransNets explicitly addresses. For us, the risk is user profiles extracted from reviews that include validation/test interactions. **Extract profiles only from training-period reviews.**
  5. k-core filtering inflates text benefits (Sachdeva & McAuley).
  6. Results copied across papers with different preprocessing.

## 3. How interpretability and scrutability are evaluated

| Method | Used in | Offline-feasible? |
|---|---|---|
| Counterfactual profile edit → change in Coverage@k of items with the edited attribute | Ramos 2024; LACE (simulated edits); TEARS (genre flip success rate); CCBR (interventions) | **Yes.** It is the main offline scrutability test. Our fixed questions make edits precise: set "durability = high" and measure the shift toward durable items. Ground truth for "durable items" comes from item-side extraction or metadata. |
| Necessity/sufficiency of explanation aspects (PN/PS) | CountER, Tan et al. CIKM 2021, https://arxiv.org/abs/2108.10539 | **Yes.** Remove or zero a user feature and check whether the item drops out of the top-K. |
| Profile groundedness/faithfulness (are claims supported by the reviews?) and coverage | GISTBench 2026, evidence-counting judge, ρ=0.67 with user surveys: https://arxiv.org/abs/2603.29112; HADSF on hallucination in LLM aspect extraction: https://arxiv.org/abs/2510.26994 | **Yes,** with an LLM judge restricted to evidence lookup plus a small manual audit (for example, 100 field-level labels) to report extractor precision. |
| LLM-as-judge or GPT-4 simulated users | LangPTune; profile-aware podcast judge https://arxiv.org/abs/2508.08777 | Partly. Useful as a supplement, but report judge-human agreement on a sample. Judges hallucinate (GISTBench). |
| Simulatability: can a reader (or an LLM given only the profile) predict the model's choice? | General XAI practice; not found in a recommender paper with explicit fields (unverified gap) | Yes, with an LLM as a proxy reader. Label it a proxy, not a human result. |
| Human user study | Ramos (5 annotators), LACE, LangPTune (crowd) | Not needed. A small annotation check (≤5 people) is feasible. |

## 4. Designs that would most convincingly show explicit features help

1. **Control ladder on the same reviews, full-ranking metrics, ≥3–5 seeds, paired tests.**
   - Rungs: (i) tuned MF/LightGCN, plus popularity and bias-only; (ii) + **shuffled** profiles, permuted across users; (iii) + **random or constant** features of the same dimension; (iv) + **item-metadata-only** user features (category/price mix of consumed items), because our exp015 shows extracted benefits are largely explained by category and price; (v) + **dense embedding of the same reviews** (MiniLM or a stronger embedding model); (vi) + explicit LLM features; (vii) explicit + dense (fusion).
   - Claim criterion: explicit features beat (ii)–(iv) clearly and close most of the gap to (v). Alternatively, they add on top of (v) in fusion. No prior LLM-profile paper runs (ii)–(iv), so this would be a real contribution.
   - Sachdeva & McAuley suggest keeping regularization (our current approach) rather than using features as input.
2. **Stratify by user activity, then cross-domain cold-start.**
   - Report gains per user bucket (for example, 1–3, 4–10, >10 training interactions). Text helps mostly for cold entities (Sachdeva & McAuley; LACE cold-start; Kusano et al. 2025). Without this, an average gain can hide where the effect occurs.
   - For cross-domain, use a CATN-style protocol: hold out overlapping users as target-cold, vary η. Use **full-ranking** metrics alongside MSE.
   - Baselines: EMCDR-style mapping, a source-domain text-embedding baseline, and popularity-in-target.
   - Explicit features have a plausible advantage here: fixed questions are domain-agnostic, which supports Radlinski's portability argument. Many fields are N/A in some domains (our exp015 finding), so test only fields applicable in both domains.
3. **Field-level ablation plus intervention tests.**
   - Leave-one-field-out and keep-one-field ablations show which questions carry the signal. Compare these with fields whose distributions just mirror category or price.
   - Add the counterfactual edit test from Section 3 (Coverage@k shift, flip success rate, PN/PS). This turns the interpretability claim into a measured, offline result.

Additional checks:
- **Leakage:** build profiles only from training-period reviews.
- **Rating skew:** with mostly positive reviews, "negative" fields will be sparse (Ramos). Report field coverage and the unknown/N.A. rate.
- **Extractor reliability:** report this from a manual sample.

## 5. Alternative feature definitions and extraction methods

- **Aspect–opinion–sentiment triples:**
  - EFM-style lexicon (Zhang 2014).
  - LLM chain prompting for semantic aspects, then aspect-specific graphs (SAGCN, "Understanding Before Recommendation", https://arxiv.org/abs/2312.16275). Claims accuracy and interpretability gains; numbers not verified.
  - Personalized aspect extraction by prompt tuning (https://arxiv.org/abs/2306.01475).
  - Hallucination control in LLM aspect extraction (HADSF, https://arxiv.org/abs/2510.26994).
- **Open-vocabulary concepts with a retrieval or cluster inventory:** LACE builds a concept inventory, then selects per-user concepts. This is an alternative to our fixed questions: domain-adaptive, and it avoids "N.A." fields.
- **User-level NL profile, then embedding:** RLMRec, TEARS, KAR and ONCE (dense). Ramos and GenUP use the text directly.
  - Profile over aggregated history: Ramos selects reviews per top feature.
  - Per-review extraction with aggregation: our current approach, and EFM.
  - I found no paper that directly compares the two (unverified gap). This is a cheap, useful ablation.
- **End-to-end-optimized profiles:** LangPTune shows that zero-shot profiles are clearly suboptimal. Training the extractor against the recommendation objective improves accuracy, but interpretability must be re-checked.
- **Personality and value inventories:** Big Five from text (Wang et al. 2021; personality survey https://arxiv.org/abs/2101.12153). Holbrook-style values are untested in recsys.
- **Text-embedding baselines** are strong for cold-start (Kusano et al. 2025). Any explicit-feature claim should be measured against them.

## Limitations of this memo

- Several numbers come from abstracts or third-party summaries: TEARS, LLM4CDR, the Wang 2021 results and the MemoryCD protocol details. These are marked unverified.
- I did not re-read EFM, NARRE, MPCN, DeepCoNN or TransNets, or Rendle 2019/2020. Claims about them are limited to well-known contributions, and no numbers are given.
- I did not find work that runs shuffled-profile controls or explicit-vs-dense comparisons on the same reviews. Such work may exist under other terms.
