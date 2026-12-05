## Notatka po spotkaniu 16.11.2026
I sąsiedztwo  
LightGCN: +5% lepiej z regularyzacją po zachowaniu sąsiedztwa; przy losowym sąsiedztwie +1%  
Sasiedztwo z thresholdem -- niezbyt dużo zyskujemy dla 0.7 -- moze inne, sprawdźmy jeszcze warzenie  
  
SASRec -- TODO: porównywanie targetów --  czy to ma sens??  
  
II - cross domain Amazon  
  
przekroje między kategoriami są niepuste; łączne patrzenie na np. 4 kategorie  
KTN -- [https://arxiv.org/pdf/2203.02018](https://www.google.com/url?q=https%3A%2F%2Farxiv.org%2Fpdf%2F2203.02018&sa=D&source=calendar&ust=1795257960000000&usg=AOvVaw0xhoqh-ZYHKKstiaraNlIv "https://www.google.com/url?q=https%3A%2F%2Farxiv.org%2Fpdf%2F2203.02018&sa=D&source=calendar&ust=1795257960000000&usg=AOvVaw0xhoqh-ZYHKKstiaraNlIv")  
CATN -- [https://arxiv.org/abs/2005.10549](https://www.google.com/url?q=https%3A%2F%2Farxiv.org%2Fabs%2F2005.10549&sa=D&source=calendar&ust=1795257960000000&usg=AOvVaw2RFijgiyhlfhmuAQQxhGRL "https://www.google.com/url?q=https%3A%2F%2Farxiv.org%2Fabs%2F2005.10549&sa=D&source=calendar&ust=1795257960000000&usg=AOvVaw2RFijgiyhlfhmuAQQxhGRL") -- TODO: sprawdzić czy jest działający kod  
  
III  
Jev -- ruszył; TODO: zdefiniować cechy  
Jak sprawdzić czy cecha się przenosi między domenami -- nieco póżniej  
  

IV -- na później  
Pomysł: jadne askepty do CATN z Jeva  
CATN -- z sąsiedztwem -- cross domain  
  
V  
sposób mapowania cech między domenami -- chyba podobne do CATN





# Notes

## 1. Profile Jev 
- Prękość ekstrakcji:
	- 1x RTX 3080: **202 okna / 122.33 s ≈ 1.65 okna/s**, dla 30 pytań;
	- lab13 15x3060: **235 zapisanych okien/min ≈ 3.92 okna/s** (prawdopodobnie można zoptymalizować lepiej zarządzając cachem)

Inspiracja do definicji cech: model wartości konsumenckich Holbrooka: https://pmc.ncbi.nlm.nih.gov/articles/PMC7465698

| Cecha/wartość | Znaczenie                                                  |
| ------------- | ---------------------------------------------------------- |
| Efektywność   | Oszczędność czasu, pieniędzy i wysiłku                     |
| Excellence    | Wysoka jakość i funkcjonalność produktu                    |
| Status        | Budowanie pozycji społecznej i prestiżu                    |
| Uznanie       | Zdobywanie szacunku i uznania innych                       |
| Zabawa        | Przyjemność i rozrywka                                     |
| Estetyka      | Wygląd, piękno i walory wizualne                           |
| Etyka         | Zgodność z zasadami moralnymi i odpowiedzialność społeczna |
| Duchowość     | Wartości duchowe i głębszy sens konsumpcji                 |

### EXP009
- 30 cech NOUL (pytanie typu tak/nie -> liczba od 0 do 1)
	- `A Noul question asks Jev to _evaluate a yes/no question and return the probability that the answer is yes` https://docs.typesafe.ai/primitives/noul
- Przykłady pytań: 
	- **efektywność**: Does the author value less manual work, supervision or repeated steps?
	- **sensoryczne**: Does the author value a desired sound, noise, smell, texture or sensory intensity?
	- **etyczne**: Does the author value ethical sourcing, animal treatment or labor practices?
	- **odkrywanie nowości**: Does the author value discovering unfamiliar experiences, ideas, techniques or alternatives?
#### Agregacja 
1. **Recenzja -> 30 cech NOUL.** (każda cecha jako osobne pytanie jev)
	   - TODO przetestować jakość przy kilku pytaniach na request  
2. Dla długich recenzji: podział na okna -> 30 pytań dla każdego -> wynik dla każdej cechy **maksimum po oknach**
3. Końcowy profil użytkownika: średnia po jego recenzjach **treningowych** liczona dla każdej cechy osobno

#### Problem: 
Brak rozróżnienia między brakiem dowodów na występowanie cechy  X a tym że użytkownik jawnie nie ceni X  (obie dostaną wynik bliski 0)

#### Wyniki (NDCG@10)
- MF (baseline): 0.**023450**
- cechy ciągłe: **0.026068** (**+11.2%**)
- cechy binarne: **0.024343** (**+3.81%**)
- MF + profile MiniLM: 
  - EXP002 (λ = 0.01): **0.027017 (+15.21%**)
  - EXP009 λ = 0.1)**:  0.02932**  (**+25.04%**)`


#### Inne eksperymenty 
Wyniki to średnia z dwóch seedów

| Wariant           | Szczegóły                                                         | Wynik NDCG@10 | Poprawa vs MF |
| ----------------- | ----------------------------------------------------------------- | ------------- | ------------- |
| Count-softmax     | Liczba wyników ≥ 0.5 dla każdej cechy, potem softmax po cechach.  | **0.024270**  | **+3.50%**    |
| Frequency-softmax | Odsetek wyników ≥ 0.5 dla każdej cechy, potem softmax po cechach. | **0.024195**  | **+3.18%**    |
| Thresholded-sum   | Suma wyników ≥ 0.5; pozostałe pomijane.                           | **0.023991**  | **+2.31%**    |
| Positive-mean     | Średnia wyników ≥ 0.5; pozostałe pomijane.                        | **0.024710**  | **+5.37%**    |
| Max               | Najwyższy wynik każdej cechy ze wszystkich recenzji użytkownika.  | **0.025417**  | **+8.39%**    |
|                   |                                                                   |               |               |
#### Weryfikacja z shuffle 
 Wyniki to średnia z 2seed x 3 shfffle 

| Wariant           | Wynik NDCG@10 | Shuffle      | Poprawa Shuffle | Poprawa prawdziwych |
| ----------------- | ------------- | ------------ | --------------- | ------------------- |
| Cechy ciągłe      | **0.026068**  | **0.022921** | **−2.25%**      | **+11.16%**         |
| Cechy binarne     | **0.024343**  | **0.023827** | **+1.61%**      | **+3.81%**          |
| Count-softmax     | **0.024270**  | **0.023920** | **+2.00%**      | **+3.50%**          |
| Frequency-softmax | **0.024195**  | **0.023933** | **+2.06%**      | **+3.18%**          |
| Thresholded-sum   | **0.023991**  | **0.023822** | **+1.59%**      | **+2.31%**          |
| Positive-mean     | **0.024710**  | **0.022518** | **−3.97%**      | **+5.37%**          |
| Max               | **0.025417**  | **0.023056** | **−1.68%**      | **+8.39%**          |

#### Analiza profili dla MemoryCD
MemoryCD:
- **323 użytkowników**
- 314 116 recenzji
- cztery domeny: Electronics, Home, Beauty, Books

Analiza profili: 
- każda z sześciu par domen ma większe podobieństwo profili **tej samej osoby** od profili różnych osób. Dla Electronics–Home:
	- surowy cosine: **0.9324** dla tej samej osoby, **0.9122** dla różnych; (dla każdego użytkownika i liczymy cos_sim jego profilu z home vs profile wszystkich innych z electronics, następnie średnia)
	- po odjęciu średniego profilu domeny: **0.5642** i **−0.0015**.
- cechy ciągłe po centrowaniu  **0.024736** (lepiej niż baseline, ale **−5.43%** gorzej od wersji bez centrowania)

#### Case study 

### EXP?? 18 cech 

#### Cechy score
1. Intensywność emocji w recenzji.
2. Znaczenie estetyki.
3. Znaczenie trwałości produktu.
4. Troska o środowisko.
5. Znaczenie zabawy i rozrywki (play)
6. Znaczenie doznań zmysłowych.
7. Inne dotyczące stylu wypowiedzi
#### Output jev: 
```
{
  "type": "score",
  "score": 0.772298,
  "confidence": 0.527988,
  "probabilities": {
    "0": 0.397058,
    "1": 0.475000,
    "2": 0.098986,
    "3": 0.016497,
    "4": 0.012459
  }
}
```
#### Cechy choice:
 Przykłady: 
1. Grupa wiekowa.
2. Etap życia.
3. Sektor zawodowy.
4. Rodzicielstwo.
5. Status związku.
6. Poziom aktywności fizycznej.
7. Częstotliwość podróżowania

##### Output jev: 
```
{
  "type": "choice",
  "choice": "unknown",
  "confidence": 0.831227,
  "probabilities": {
    "not_parent": 0.093912,
    "parent": 0.018603,
    "unknown": 0.887485
  }
}
```


#### Agregacja 
- Skala 0–4: odległość Wassersteina-1 (Earth Mover’s Distance). Porównujemy rozkłady ocen, uwzględniając odległość między poziomami. Zamieniamy odległość na podobieństwo: 1 − W₁/4. Oceny 2 i 3 są więc bliższe niż 0 i 4.
- Kategorie: współczynnik Bhattacharyyi. Mierzymy nakładanie się prawdopodobieństw tych samych kategorii: Σ√(pᵢqᵢ). Pomijamy unknown; jeśli dominuje u któregoś użytkownika, wkład cechy wynosi zero.

Następnie bierzemy średnią podobieństw wszystkich 18 cech, wybieramy 20 najbliższych użytkowników i normalizujemy ich wagi do sumy 1

#### (ongoing) Wyniki
- NDCG@10: 0,026541 -- 13,18%




### (ongoing) Kolejne 33 cechy
więcej cech quasi-identifiers, big five


### Trening LightGCN z profilami Jev
Do uzupełnienia: nie znalazłem potwierdzonych wyników. Poniższe eksperymenty dotyczą profili MiniLM.


## 2. LightGCN

### EXP011

#### Warianty 
- top-K (10/20/50)
- progi (0.6/0.7/0.8)
- ich połączenie, 
- wagi równe/cosine 
- λ=0.01/0.03.
 
 +kontrole shuffle, 

 

| Sąsiedztwo               | Średnia liczba sąsiadów |      Mediana | Użytkownicy bez sąsiadów |
| ------------------------ | ----------------------: | -----------: | -----------------------: |
| Próg 0.6                 |                   2 117 |        1 251 |                     2.2% |
| Próg 0.7                 |                     357 |           60 |                    17.1% |
| Próg 0.8                 |                    14.7 |            0 |                    64.9% |
| Top-10 / top-20 / top-50 |            10 / 20 / 50 | 10 / 20 / 50 |            ≈0% (3 osoby) |
| Top-20 + próg 0.6        |                    18.8 |           20 |                     2.2% |
| Top-20 + próg 0.7        |                    13.7 |           20 |                    17.1% |
| Top-20 + próg 0.8        |                     3.7 |            0 |                    64.9% |

## Wyniki 
 Najlepszy LightGCN: próg 0.6, cosine, λ=0.01

| LightGCN             | Walidacja NDCG@10 |    Test NDCG@10 |
| -------------------- | ----------------: | --------------: |
| Baseline             |           0.03810 |         0.03303 |
| Prawdziwe profile    |   0.04012 (+5.3%) | 0.03375 (+2.2%) |
| Przetasowane profile |   0.03862 (+1.4%) | 0.03337 (+1.0%) |


- Top-50 daje podobny zysk (+2.1% test)
- Próg 0.8 odcina 65% użytkowników od regularyzacji
- Wagi równe i cosine dają podobne wyniki; λ=0.03 pogarsza walidację we wszystkich wariantach LightGCN.
- Wcześniejszy wynik **+5.25% test** pochodzi z 006, z innym baseline'em (0.031484).

[Pełne wyniki 011 w W&B](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/reports/011-Profile-neighbourhoods--VmlldzoxODM4Mjg0Ng==).

#### Wszystkie warianty LightGCN — NDCG@10

W każdej parze kolumn: walidacja / test. Jeden seed; wybór konfiguracji na walidacji. Baseline: **0.038098 / 0.033030**. Kontrola shuffle jest w tabeli powyżej.

**Top-K**

| Sąsiedztwo | Wagi | λ=0.01 (valid / test) | λ=0.03 (valid / test) |
|---|---|---:|---:|
| Top-10 | cosine | [0.039671 / 0.033569](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/ovl7qs6v) | [0.037391 / 0.032272](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/nw7gh7yz) |
| Top-10 | równe | [0.039705 / 0.033717](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/v31x7dou) | [0.037455 / 0.032291](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/37eqtdoc) |
| Top-20 | cosine | [0.039968 / 0.033742](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/94cz8tqe) | [0.037022 / 0.032245](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/uc3if9xq) |
| Top-20 | równe | [0.039965 / 0.033774](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/44hh3nju) | [0.037059 / 0.032182](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/ea6xw822) |
| Top-50 | cosine | [0.040104 / 0.033729](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/bin9ta1d) | [0.037865 / 0.032407](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/lcgfa611) |
| Top-50 | równe | [0.040099 / 0.033748](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/ycowijvt) | [0.037872 / 0.032464](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/gfkmn79f) |

**Próg podobieństwa**

| Sąsiedztwo | Wagi | λ=0.01 (valid / test) | λ=0.03 (valid / test) |
|---|---|---:|---:|
| Próg 0.6 | cosine | [0.040124 / 0.033751](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/rpbbrant) | [0.038007 / 0.032872](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/y5d4sbwp) |
| Próg 0.6 | równe | [0.039792 / 0.033446](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/zdvv8trq) | [0.037952 / 0.032655](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/e7pftwf4) |
| Próg 0.7 | cosine | [0.039016 / 0.033020](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/4x15cbr8) | [0.036879 / 0.031967](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/rgdejla0) |
| Próg 0.7 | równe | [0.038982 / 0.033063](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/xz717w8b) | [0.036878 / 0.031922](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/1myfot72) |
| Próg 0.8 | cosine | [0.038067 / 0.032357](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/28a2nkrx) | [0.036240 / 0.030709](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/avmh8bg7) |
| Próg 0.8 | równe | [0.038063 / 0.032342](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/arylclq9) | [0.036255 / 0.030725](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/c6y4czix) |

**Top-K + próg**

| Sąsiedztwo | Wagi | λ=0.01 (valid / test) | λ=0.03 (valid / test) |
|---|---|---:|---:|
| Top-10 + próg 0.6 | cosine | [0.039678 / 0.033522](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/m61fdwu9) | [0.036213 / 0.031762](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/wqyh72lu) |
| Top-10 + próg 0.6 | równe | [0.039669 / 0.033564](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/nxdcokli) | [0.036219 / 0.031784](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/e5foophs) |
| Top-10 + próg 0.7 | cosine | [0.039100 / 0.032808](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/o5542r0i) | [0.034899 / 0.030357](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/cdqijrpc) |
| Top-10 + próg 0.7 | równe | [0.039105 / 0.032756](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/lanq6hh0) | [0.034891 / 0.030368](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/t36iksla) |
| Top-10 + próg 0.8 | cosine | [0.037830 / 0.032687](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/ag5fm4b8) | [0.036047 / 0.030591](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/pa08gqvp) |
| Top-10 + próg 0.8 | równe | [0.037814 / 0.032672](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/z5qoeih4) | [0.036053 / 0.030574](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/miek9t0d) |
| Top-20 + próg 0.6 | cosine | [0.039827 / 0.033556](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/3wpvogmw) | [0.037406 / 0.032426](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/cpeef8y0) |
| Top-20 + próg 0.6 | równe | [0.039866 / 0.033581](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/gpwl13v0) | [0.037390 / 0.032496](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/wkquqlhu) |
| Top-20 + próg 0.7 | cosine | [0.039172 / 0.033081](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/bj2nzmn2) | [0.036684 / 0.031857](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/qelypspv) |
| Top-20 + próg 0.7 | równe | [0.039102 / 0.032914](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/3dfdnb29) | [0.036714 / 0.031886](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/bgkjj8em) |
| Top-20 + próg 0.8 | cosine | [0.037869 / 0.032665](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/2s2nqdcy) | [0.036473 / 0.031228](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/hp11eush) |
| Top-20 + próg 0.8 | równe | [0.037862 / 0.032677](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/lxgemzzl) | [0.036425 / 0.031232](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/jynvkxmb) |
| Top-50 + próg 0.6 | cosine | [0.039660 / 0.033286](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/k7kcv10t) | [0.037575 / 0.032264](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/40lziocc) |
| Top-50 + próg 0.6 | równe | [0.039624 / 0.033280](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/syaxb3fh) | [0.037568 / 0.032082](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/mtpbwsr4) |
| Top-50 + próg 0.7 | cosine | [0.039334 / 0.033228](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/ovudzt4y) | [0.036076 / 0.031784](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/nnp7dltc) |
| Top-50 + próg 0.7 | równe | [0.039331 / 0.033230](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/8otizuiu) | [0.036075 / 0.032068](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/k0q7rt45) |
| Top-50 + próg 0.8 | cosine | [0.037844 / 0.032385](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/9ouq5ly3) | [0.036144 / 0.030877](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/bh7ec58w) |
| Top-50 + próg 0.8 | równe | [0.037834 / 0.032596](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/mffzscyj) | [0.036535 / 0.031129](https://forge.coreweave.com/wandb/adrian-walczak119-iiuwr/recsysup/runs/2387edng) |
### EXP12 Dodatkowe testy

Stały graf top-20/cosine, jeden seed, tylko walidacja. W tabeli lepszy wynik z λ∈{0.001, 0.01}; baseline: **0.038098**. 

| Kara                      | Embeddingi |     λ | Walidacja NDCG@10 |
| ------------------------- | ---------- | ----: | ----------------: |
| Do średniej sąsiadów      | Końcowe    |  0.01 |      **0.039968** |
| Do średniej sąsiadów      | Początkowe | 0.001 |          0.039505 |
| do każdego sąsiada        | Końcowe    |  0.01 |          0.038512 |
| L2 do każdego sąsiada     | Początkowe | 0.001 |          0.039448 |
| Cosine do każdego sąsiada | Końcowe    | 0.001 |      **0.037420** |


## 3. SASRec 
2 warianty regularyzacji:
- **Zgodność historii** - podobni użytkownicy powinni mieć zbliżone reprezentacje historii.
- **Zgodność targetów** - podobni użytkownicy powinni podobnie oceniać tę samą parę produktów

- Zgodność historii: **+20,3%**, po shuffle: **+18,5%**.
- Zgodność targetów: **+9,8%**, po shuffle: **−5,7%**.
Obie poprawy względem **MF baseline: 0.023450**.
- Najlepszy wynik:  regularyzacja reprezentacji historii: NDCG@10 wyższe o 25,2% od zwykłego SASRec. 


## Catn 
Kod jest dostępny: https://github.com/WHUIR/CATN/blob/master/utils/CATN.py
