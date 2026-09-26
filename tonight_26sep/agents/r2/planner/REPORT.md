# Planner report (round 2) — gap analysis, file ranking, submission schedule

Status: v4 19:30 IST — 3 submissions left, all tonight (decision card §0, schedule §3). Work files: `~/amlc_ws/agents/r2/planner/work/`.
All numbers measured read-only on local data. "units" = per-S1 F0.5 summed over the 259,452 France S1
(1 unit = 1/259,452 France = 5.77e-7 LB). F6 − F3 = +0.00283 France = +734 units (the only exact France label).


## 0. Decision card (19:30) — read this first
- **#1 (~21:00):** US/IN = combiner A (+U1) ⊕ France = `~/amlc_ws/agents/r2/planner/work/subs/matching_results_F6_R14_KA_fill_dev_cap_repro.tsv`
  (md5 1490fa9c…). Build: `python ~/amlc_ws/agents/r2/planner/work/combine.py <A_US/IN.tsv> <that France file> OUT.tsv`
  (keeps S1 order; checks 1,732,544 S1, vendor re-use, generator cap). **E[LB] ≈ 0.9893.**
- **#2 (~22:00):** LB1 ≥ 0.9888 → #1 + ADD (bet; if ADD not ready, run the isolation below). LB1 < 0.9888 → F6 US/IN ⊕ same
  France rows (isolation: France = LB2 − 0.98725, A+U1 = LB1 − LB2).
- **#3 (~23:00):** final = best-evidence file (re-submit #1 if #2 lost; in the isolation branch keep only positive blocks).
- Withdrawn: R3 (every labelled setting says the removed pairs are ~99% true), EFR (selection trap), DEV-free variants are
  only fallbacks. Not worth a slot: France micro-blocks (≤ +0.00005 LB each), legal-form pool rule (F6 already applies it).
- Before #1: run `python ~/amlc_ws/agents/r2/planner/work/usin_audit.py <A file>` (red flags: many 1/k-pool adds, decoy-word
  adds, cap violations).

## 1. Gap table (where the remaining points are)

LB needs +0.00305 over F6 (0.98725 → 0.9903). Loss of F6: US/IN 0.0099 (x0.8502 → 0.0084 LB), France 0.029
(x0.1498 → 0.0043 LB).

### 1a. US/IN — loss decomposition of an in-distribution system of F6's quality
(our v2 France-route model, US/IN OOF, CV 0.98913; "gain if this class were fixed", real labels; `work/decomp.py`)

| class | US gain | India gain | pairs (US / IN, 300k-S1 universe) |
|---|---|---|---|
| total loss | 0.01159 | 0.00979 | |
| FN, empty-address vendor, name core shared by >=2 S1 (the 1/k pool) | **0.00415** | **0.00363** | 8,250 / 5,135 |
| FN, empty-address vendor, name core unique | **0.00258** | 0.00167 | 5,243 / 2,178 |
| FN, true pair not in candidates (blocking) | 0.00168 | 0.00136 | 3,231 / 1,942 |
| FN, other (in candidates, has address) | 0.00152 | 0.00155 | 2,979 / 2,110 |
| FP, vendor belongs to another S1 | 0.00073 | 0.00105 | 423 / 458 |
| FP, decoy with shifted house number | 0.00060 | 0.00005 | 313 / 17 |
| FP, other decoy | 0.00062 | 0.00070 | 321 / 263 |
| all FN fixed / all FP fixed | 0.00964 / 0.00197 | 0.00799 / 0.00181 | |

- US/IN loss is 83% recall, and 55–58% of it is empty-address vendors (1/k pool + unique-name no-address).
  Blocking is only 0.0014–0.0017. FP classes roughly double on test (2x decoy density): about +0.001 more loss.
- US/IN upside = the empty-address vendor decision (pool tie-breaking; accepting unique-name no-address vendors — R4
  is exactly this and passed on India). Realistic post-processing gain +0.0005–0.0015 US/IN (+0.0004–0.0013 LB).

### 1b. Unseen-country analog (India proxy q35, US-trained, labels; same script)
Loss 0.03245 = FN blocking **0.0134** + FN other in-candidate **0.0103** + FP other decoys **0.0057** + FN 1/k pool
0.0021 + FP wrong parent 0.0014 + FP number-shift decoy 0.0004 + FN unique no-address 0.0005. S1-level emptiness errors
= 25% of the loss (665 non-empty S1 predicted empty = 0.0055; 310 empty S1 predicted non-empty = 0.0026).

### 1c. France — anatomy of the F6 vs our-model disagreement (label-free; `work/fr_union.py`, `audit1-4.py`)
- F6 and F3 differ on **61,969 France S1 (24%)**: 44,488 F6-only pairs, 27,846 F3-only pairs. v2 ~ F3 (agreement
  0.989); v2-only 28,124 / F6-only 43,619.
- **12,841 of F6's selected pairs (1.5% of F6; 29% of F6-only) are NOT in our w50 candidate set** — our France system can
  never select them. 79% share no name token with the S1, 53% sit at the S1's exact address: the "invented brand at the
  exact address" rename hole. F6's own candidate file (in its zip, 22 cands/S1) contains 99.96% of everything F3/v2
  select, i.e. F6's France blocking dominates ours. Round-1's France w50-miss estimate (5.6–11k) is at best the low end.
- F6-only pairs inside w50 (31,647): 34% are empty-address vendors (1.4% among agreed pairs); ~6.4k are
  **identical-name, empty-address vendors whose name core is unique among France S1**: our model gives p~0.5 (LLM logit
  median 0.7) and drops them; F6 takes them (R4's cell, 90.8% true on India).
- v2-only pairs (28,124; only 877 conflict with an F6 vendor assignment — F6 leaves those vendors unassigned): our model is
  confident (p median 0.99), but they are enriched in the decoy recipe: vendor adds a decoy-only word
  (participations/holding/distribution/associes/international) 13%, a dual word (france/groupe/developpement) 24%, same
  street with another house number 16%. Non-LLM systems (A0 = 0.9812 file, S0 stock, C0 Chavhan) select 80–99% of the
  same-address ones; F6's core-name reranker rejects all of them.
- R3 pairs (5,348 same-address category-word swaps that F6 selects): v2 selects only 35% (LLM logit median 1.4), non-LLM
  systems 88–96%. Break-even P(true) for removing them ~0.72.

Implication: F6's France edge (+734 units) = recall that F6 has and we cannot reach (renames outside w50, unique-name
empty-address vendors) net of two big undecided blocks: our ~27k confident extras and F6's 5.3k R3 pairs. Each block is
worth up to +-0.003–0.005 France; these are what France probes should measure.

### 1d. NEW (18:45): France "recipe test" — F6 misses ~8.6k same-address filler variants that our model gets
Label-free test, validated on US/IN labels: the generator adds DECOY words together with a house-number shift, and
true-noise words at the same address. For each added word, alpha = n(same address)/n(same street, other number) over
all candidate pairs (`work/alpha.py`, `recipe.py`):
- pure decoy words: participations 0.070, holding 0.044, distribution 0.057, international 0.067;
- filler words: "et fils" 13.1, "& associes" 10.5, "& fils" 12.3, cie 2.5, services 2.6;
- mixture words: developpement 0.37, france 0.45, groupe 0.42.
On US/IN train (labels) the same statistic separates exactly: words mostly at the same address have
P(true | same address) = 0.999 (US) / 0.989 (India); decoy-vocabulary words at the same address (group, holdings,
enterprises) 0.0. Mixture model (decoys put 4–7% of their occurrences at the same address) → P(true | same address):
filler ~0.98–0.995; developpement ~0.84, france ~0.87, groupe ~0.86 (this estimator is conservative on the two US
mixture words: predicted 0.86/0.95 vs actual 0.94/0.99 for co/partners).
How the systems treat same-address additions (share selected, F6 vs v2): et+fils 0.46 vs 0.86; & associes 0.45 vs 0.93;
& fils 0.20 vs 0.88; developpement **0.015** vs 0.83; groupe 0.95 vs 0.80; france 0.96 vs 0.93. Mechanism: F6's reranker
was trained on US/IN where "associates" is a decoy word (P(true | added, empty address) = 0.004 in train) and "& sons"
barely exists; its canonicaliser strips france/groupe but not these words. So **F6 has a recall blind spot on French
filler variants**; our LLM gets them. (The briefing's grouping of "associes" with decoy words came from the injection
ratio, which does not distinguish noise from decoys.)

Files built (US/IN rows identical to F6, France = F6 + v2-only same-address additions whose added words are all in
{et, fils, &, associes, cie, services} with <= 1 dropped word; vendor not used by F6; validator PASS incl. --check-ids):
| file (`~/amlc_ws/agents/r2/planner/work/subs/`) | France adds | E[dFrance] at P(true) = 0.99 / 0.95 / 0.90 / 0.80 | E[dLB] central |
|---|---|---|---|
| matching_results_F6R14_fill.tsv (md5 9f6165eb…) | +8,633 | +0.0030 / +0.0026 / +0.0020 / +0.0009 | **+0.00040** |
| matching_results_F6R134_fill.tsv (md5 ce872a97…) | R3 removal + 8,636 | same + R3 effect | +0.0004 + R3 |
| matching_results_F6R14_fill_dev.tsv (md5 02316361…) | +8,633 fill + 4,368 developpement | +0.0037 (dev 0.84) / +0.0007 (dev 0.5) / −0.0015 (dev 0.3) | +0.0005 |
| matching_results_F6R134_fill_dev.tsv (md5 20775075…) | all three | | |
Break-even P(true) for an added pair ~0.72 (190 of the fill adds go into S1 that F6 left empty: +1/−1 each).

### 1e. France pattern audit per system over ALL candidates (w50 ∪ F6 candidates; `work/recipe_audit.py`)
Counts of selected pairs by recipe class (added words classified by the recipe test of 1d):
| class (address) | candidates | F6 | v2 | F3 | F6-only | v2-only | est. P(true) |
|---|---|---|---|---|---|---|---|
| filler words, same address | 29,869 | 19,181 | 27,370 | 27,135 | 424 | **8,613** | ~0.98 |
| france/groupe/developpement, same address | 16,637 | 10,705 | 14,018 | 13,966 | 1,157 | **4,470** | ~0.85 |
| france/groupe/developpement, same street other number | 83,289 | 67 | **828** | **1,346** | 53 | 814 | ~0.03 (decoy recipe) |
| pure decoy word (participations/holding/...), any | 320k | 76 | 146 | 200 | | | ~0 |
| identical/sub-name, empty address | 188,873 | 21,603 | 12,312 | 12,132 | **10,091** | 800 | 0.97 if name unique (6.4k), ~0.5–0.65 if shared (3.2k) |
| identical/sub-name, other house number | 94,696 | 5,613 | 7,119 | 7,609 | 670 | 2,176 | ? (India: model-selected 94% true) |
| rename (no shared token), same address | 259,388 | 80,918 | 67,434 | 65,571 | **15,989** | 2,505 | ~0.8–0.9 (train) |
So: F6 is precise on the decoy recipe (67 vs our 828/1,346 decoy-recipe acceptances) and has the rename/empty-address
recall; our model has the filler/mixture-word recall. The best France file is F6 + our same-address filler (+ mixture)
additions (+ R3 if category swaps are decoys) — i.e. the fill files, not ours-based files.

### 1f. Tested and negative (US/IN 1/k pool)
Size-biased count prior ("the pool vendor belongs to the S1 with more other vendors"): on train labels the S1 with the
most other vendors is the parent 46.7% of the time for k=2 (random 50%), 29.7% for k=3 (33%) — slightly anti-correlated,
never near the 0.72 break-even. No usable count-structure tie-breaker for the pool (`work/pool_prior.py`). F6's France
pool assignments (3,224 F6-only empty-address pairs whose name is shared by >=2 France S1) are ~break-even (top-1
P(true) ~0.6–0.7 in-distribution): removing them is worth at most ~+70 units; low priority.

### 1g. Ranking-method validation (the "ledger") — honest result
`work/ledger.py`: every France file scored by Monte-Carlo expected F0.5 under recipe-class P(true) priors, with a sweep over
the uncertain priors. Falsification test = the one exact France label (F3 − F6 = −734 units):
- central priors predict F3 − F6 = **−25** (sweep −478 … +884) → the ledger FAILS the anchor at central priors; it only
  reproduces −734 if renames at the same address are ~0.95+ true and the identical-name/other-number and mixture-word
  classes are lower. Its absolute level (0.82) is also far below 0.971. **Do not use it to rank ours-based vs F6-based
  files** (it ranked ours-based files +1,100–1,400 units above F6, contradicting the LB).
- What IS robust across the whole sweep: the fill marginal on top of F6 (+1,000–1,180 units in the ledger; +520–780 units
  in the calibrated per-S1 computation where F6's other pairs are true) and the sign of R14 (+85…+117).
- What the anchor itself implies: F3 carries the fill/mixture pairs (worth ≈ +900 units by the recipe test) and still loses
  734 → F6's exclusive recall (same-address renames, unique-name empty-address vendors; 12.8k of them outside our w50) is
  worth ≳ +1,300 units and is high-precision. Hence F6 must stay the France base; ours-based files are ranked by the anchor
  (F3-like, below F6), not by any label-free statistic.
- Label-free statistics that FAIL the anchor/India tests (do not use): decision-count histogram TV (rewards over-prediction:
  A1 is closest to the invariant but ~0.014 worse than F6), self-expected F0.5, pattern-rate ledgers with train rates.
- Label-free statistics that pass: the recipe test on added words (validated on US/IN labels, 1d), exact S1-stratified LB
  additivity (below).

### 1h. R3 downgraded (postproc's in-distribution evidence, exp5_r3.log)
On US/IN train labels, pairs a strong model SELECTS inside the R3 cell are 98.7% (India) / 100% (US) true; removing them
costs −0.0022 / −0.0037. France R3 = 5,348 F6-selected pairs, of which our LLM keeps 35%. P(true) unknown; E[R3] ≈ 0 with
a fat negative tail. R3 must never ride in the first/biggest submission; test it alone or skip it.

## 2. Ranking of the files (v3 19:10; R3 withdrawn; US/IN = F6 rows unless stated)
| rank | file | E[dLB vs F6] | basis |
|---|---|---|---|
| 1 | **A+U1 ⊕ planner F6_R14_KA_fill_dev** | +0.0013 + 0.00055 + 0.0002 ≈ **+0.0020 → ~0.9893** | A HOLD-validated; FILL/DEV by recipe + prefix-signature tests |
| 2 | A+U1 ⊕ heur F6_R14_KA_fill | ≈ +0.0018 → ~0.9891 | same without DEV |
| 3 | F6 US/IN ⊕ planner F6_R14_KA_fill_dev | +0.00075 → ~0.9880 | France-only |
| 4 | F6 US/IN ⊕ heur F6_R14_KA_fill | +0.00055 → ~0.9878 | France-only (postproc est 0.9878) |
| 5 | planner F6R14_fill_dev / F6R14_fill | +0.0006 / +0.0004 | subsets without KeyA |
| 6 | heur F6_R14 | +0.00004 | R1+R4 only |
| — | anything with R3 (F6_R134*, planner F6R134_*) | R3 ≈ −0.002…−0.004 France if France behaves like every labelled setting | withdrawn |
| — | v3blend_f6op_R14, v3blend_R14, oursV2_R14, oursF3_* | F3-like (−0.0004 LB) | ours-based France loses F6's rename/empty-address recall |

### 1i. NEW 19:00 — decoy "prefix signature" (label-free, validated on train) confirms FILL and rehabilitates DEV
Train, same-address single-word additions: the decoy recipe PREPENDS the word (US decoys: added word is the first name token
77% vs 6% for true pairs; India 15% vs 6%) and sometimes lowercases the name (3.3–3.9% vs 0.1%). France pure decoy words
(participations/holding/distribution/international) at the same address: prefix 87%, lowercase 3.0% → France uses the
prefix recipe. Same-address candidates by added word and by who selects them (`work/render_test.py`):
| group | rejected by both: prefix / lowercase | selected (both or one): prefix / lowercase |
|---|---|---|
| france | 0.96 / 0.028 (11,121 pairs = decoys) | 0.07 / 0.000 (both 5,282) |
| groupe | 0.84 / 0.019 (4,042) | 0.08 / 0.001 (both 5,137); F6-only 1,060: 0.10 / 0.014 |
| developpement | 0.70 / 0.013 (3,981) | **v2-only 4,852: 0.06 / 0.000** |
| filler | 0.08 / 0.004 (2,229) | **v2-only 8,733: 0.02 / 0.000**; both 18,362: 0.05 / 0.001 |
So both systems already reject the prefixed (decoy) france/groupe additions and keep the appended (true) ones; the v2-only
FILL and DEV adds carry the TRUE signature (mixture estimate: DEV adds ~97% true, FILL ~100%). F6 rejects appended
developpement variants 99% of the time → F6 false negatives. (Earlier α-estimate for DEV, 0.84, was conservative.)
DEV adds built on top of postproc's F6_R14_KA_fill: `work/subs/matching_results_F6_R14_KA_fill_dev.tsv`
(md5 37fcae44…, validator PASS --check-ids; US/IN rows = F6; +4,368 France pairs; E[dLB] +0.00020 at P=0.97, +0.00009 at
0.84, break-even P≈0.73).

## 3. Schedule (v3, 19:05) — ONLY 3 submissions, all tonight
Blocks (E[dLB] vs F6 0.98725): A = combiner (+0.0012, HOLD-validated, test-transfer risk), U1 on A (+0.0001),
FR = R14 + KeyA + FILL (+0.00055), DEV (+0.0002), ADD on A (+0.0002, below its lane's gate), R3 withdrawn.
US/IN and France blocks add exactly (disjoint S1); France sub-blocks overlap on <4% of their S1.

**#1 (~21:00) — all well-supported blocks:** US/IN = A+U1 ⊕ France = `planner/work/subs/matching_results_F6_R14_KA_fill_dev_cap_repro.tsv` (md5 1490fa9c…; produced deterministically by `work/make_fr_fill_dev.py <heur F6_R14_KA_fill.tsv (md5 7308f6c7…)> OUT` = postproc's file + 4,362 DEV adds − 14 over-cap adds; use this one for the zip)
(France rows only; = postproc F6_R14_KA_fill + DEV). **E[LB] ≈ 0.9893** (0.9887 if A transfers at half strength).
Fallbacks before 21:00: if A's test decisions fail their sanity checks → US/IN = F6 (E 0.9880); if postproc's FILL
selected-pairs test comes back clearly negative → France = heur F6_R14_KA (no FILL/DEV).

**#2 (~22:00) — decided by LB1:**
- (a) LB1 ≥ 0.9888 (all blocks delivered ~as predicted): #2 = #1 + ADD on A (the only remaining positive-EV block,
  +0.0002 on labels) → ADD = LB2 − LB1. If ADD is not ready, #2 = the isolation probe of (b) instead (plan B, conservative:
  it catches the rare case "A strongly positive but France slightly negative" that a good LB1 can hide). The France
  micro-bets (2,415 neither-selected filler pairs ≈ +0.00003 LB; EFR withdrawn) are not worth a slot.
- (b) LB1 < 0.9888: #2 = F6 US/IN ⊕ the same France rows → France block = LB2 − 0.98725 (exact), A+U1 = LB1 − LB2 (exact).

**#3 (~23:00) — final = best-evidence file (assume the last/zip file is what counts):**
- (a) → #3 = #2 if LB2 > LB1, else #1 re-submitted (so the last submission is the best measured file).
- (b) → #3 = [A+U1 if LB1 − LB2 > 0 else F6 US/IN] ⊕ [#1 France rows if LB2 > 0.98725 else F6's France rows].
  If both blocks are positive but small, #3 = #1 (+ADD only if its lane re-measures it above gate on top of A).
- If the platform keeps the BEST of all submissions instead of the last, use #3 for one more bet on top of the best file.
Predicted LB of every #3 option = F6 + measured blocks (additivity); the zip must reproduce exactly that file (combiner A +
F6 pipeline + France rules + our v2 France selections for FILL/DEV).

## 4. After #1 — where the remaining points are (v3 19:25)
Expected composition of #1: US/IN 0.99011 + 0.00156 (A+U1, HOLD) ≈ 0.9917 → 0.8431 LB; France 0.9710 + 0.0050 (R14+KeyA+FILL+DEV)
≈ 0.9760 → 0.1462 LB; **LB ≈ 0.9893**. Reaching 0.9903 needs another +0.0010 LB = France +0.0064 or US/IN +0.0011 — no
measured lever of that size is left for tonight; the realistic target is 0.9889–0.9895.
| where | remaining loss (LB) | biggest pieces | status |
|---|---|---|---|
| US/IN | ~0.0070 | 1/k pool FN ~0.0033, unique-name no-address FN ~0.0018, blocking ~0.0013, FP ~0.0017 (x2 decoys on test) | pool: no tie-breaker exists (count prior tested, fails); R4-type adds partly in ADD/usin R4 |
| France | ~0.0036 | recall holes outside both candidate sets (renames), 1/k pools, decoys at crowded addresses | label-free only; small blocks left |
Small France micro-blocks with train-analog support (each <= +0.00006 LB; candidates for a #2 bundle only):
- EFR (remove F6's empty-address vendors whose name adds a word: ~600 pairs) — WITHDRAWN at 19:30: selection trap. On
  train the cell's base rate is 0.3–0.4% true, but the pairs a model SELECTS in it are 83–85% true (`work/`, inline check);
  break-even for removal is 0.72, so removal is not supported.
- 2,415 same-address appended-filler pairs selected by neither system (v2 p median 0.46; prefix 9%): ~+0.0001 LB, riskier.

Pre-registered reading of postproc's pending FILL "selection trap" test (our-selected, F6-rejected, same address, noise
words only, on US/IN labels): in US/IN F6 is in-distribution, so its rejections there are informed; in France the same
words are rejected by F6 for a mechanistic reason (US-trained reranker; "associates"/"sons" are empty-address decoy words in
train, P(true) 0.004/0.0) while the France pairs carry the true-noise signature (same-address-only alpha 10–13, appended not
prepended, never lowercased). Only a clearly negative US/IN result (FILL-analog pairs < 70% true) should pull FILL from #1.

## 5. Splicing note for #1–#3
Country always agrees within a pair and one-parent never crosses countries, so a file = US/IN rows from the chosen US/IN
file + France rows from the chosen France file (split by test_source1 country; 259,452 France S1). All planner France files
carry F6's US/IN rows unchanged (verified: US and India agreement with F6 = 1.00000), so either side can be taken verbatim.
#1 France rows file: `~/amlc_ws/agents/r2/planner/work/subs/matching_results_F6_R14_KA_fill_dev.tsv` (871,539 France pairs,
3.359/S1, empty 5.69%; F6: 3.296/S1, empty 5.83%).

## 6. Label-free audit tool for A / ADD test files (ready)
`python ~/amlc_ws/agents/r2/planner/work/usin_audit.py <file.tsv>` (5 s, CPU): US/IN pairs added/removed vs F6 by
address cell × name cell, share of 1/k-pool pairs (empty address, name shared by >=2 S1), decoy-vocabulary words (train
P(true)=0), prefix signature, and red-flag adds (decoy word, or an added word with a shifted number or an empty address —
train P(true) 0.3–0.4% for the latter unless model-selected). Dry run on the old 0.98186 file (known worse US/IN):
+47.7k/−25.7k pairs, 31% of its adds are 1/k-pool guesses, 7.9k red-flag adds — the kind of profile that should block a file.

## 7. Generator cap (19:15)
Train truth never has more than 5 S2 or 6 S3 vendors per S1 (hard generator cap; F6 respects it). heur F6_R14_KA_fill has 12
S1 over the cap (11 S2>5, 1 S3>6) and the planner _dev file 14; `work/enforce_cap.py IN OUT` drops the non-F6 adds in
over-cap groups (14 pairs) → `work/subs/matching_results_F6_R14_KA_fill_dev_cap.tsv` (validator PASS --check-ids, md5
076761d9…). Apply the same check to A's and ADD's US/IN rows (`usin_audit.py` now prints cap violations).

## 8. Reproducibility of the France rows (19:20)
`work/make_fr_fill_dev.py BASE OUT` is self-contained (inputs: postproc's F6_R14_KA_fill TSV, v2 France decisions
`fv2/runs/v2/fr_pred/pair_probs.parquet`, parsed France records `agents/ideas/france_route_scratch/fr_t{1,2,3}.parquet`);
two runs give the same md5 (1490fa9c…). The DEV rule and the cap are documented in its docstring for the methodology doc.
(The earlier `_dev_cap.tsv`, md5 076761d9…, differs by 6 DEV pairs because the scripted rule also requires >= 1 shared name
token; prefer the _repro file.)

## 9. Tested gap: legal-form tie-breaker for the 1/k pool (19:25) — strong signal, but F6 already uses it
Train labels: empty-address vendor, name core shared by 2–6 S1 of its country. If the vendor carries a legal form and
exactly ONE of the k S1 has the same legal form, that S1 is the parent 92.7% of the time (13,379 train pairs; 83% if the
vendor has no legal form is included; exact-raw-name uniqueness 82.7%). Our v2 France-route model does NOT use it
(selects 8.7% of these picks; median p 0.54): on its US/IN OOF the rule adds 1,498 pairs at 91.4% precision,
dF +0.00029 US / +0.00025 India (`work/legal_pool_oof.py`). But on TEST, F6 already assigns 97.6% (US) / 96.9% (India) /
91.0% (France) of the rule's picks to the same S1 (its listwise CE sees the legal suffix): residual adds 92 US + 126 India
+ 245 France (≈ +0.00001 US/IN LB, +0.00005 France LB) — not worth a slot; noted for any ours-based US/IN system and
for A (A must not undo these). It also means F6's France pool assignments are mostly legal-unique picks (~0.9 precise):
leave them.
