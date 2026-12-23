"""Both-side correlations of the redundant pairs, and the greedy choice replay check."""
from score import *
for a, b in [("adaptation_fidelity_v2","franchise_continuity"),("factual_accuracy","grounded_realism"),("protagonist_admirability","character_warmth"),
 ("humor_subtlety_v2","grounded_realism"),("action_density","character_vs_plot"),("absurdist_weirdness","art_house_form"),("plausibility","grounded_realism"),
 ("candid_portrayal","character_warmth"),("social_issues","tonal_levity"),("family_coviewing","violence_gore"),("romance_earnestness","character_warmth"),
 ("shown_threat","violence_gore"),("plot_twists","complexity"),("real_life_basis","grounded_realism"),("classic_repertoire","vintage_era_style")]:
    (n1, r1), (n2, r2) = corr(a, b, "work"), corr(a, b, "preference")
    print(f"{a} ~ {b}: work {r1:.2f} n={n1}; pref {r2:.2f} n={n2}")
