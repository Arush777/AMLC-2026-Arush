# Round-2 "recall" — France recall keys + candidate-set cascade (live log, newest results appended)

Work dir: ~/amlc_ws/agents/r2/recall/ . Pre-registered gates (from the brief): a key ships only if
(a) precision on the labelled US/IN train analog (same key definition, pairs outside w50) >= 0.80 AND
(b) India-rehearsal F0.5 (india_q35_sel `sel` + key additions, one parent/vendor, cap 11) does not drop.

## SUMMARY (final, 19:13 IST) — verdicts and numbers
**Recall keys (France pairs the scorer never sees / rejects).**
| key | labelled precision (train, outside w50) | India rehearsal (base 0.96755) | France pairs | verdict |
|---|---|---|---|---|
| **A** one-token invented name at the exact address of exactly one S1 (+ address numbers subset) | US 0.990, IN 0.925; inside w50 0.998 / 0.995 | +0.00021 (317 adds, 98.4% true); all-nonselected +0.00025 (365, 98.6%) | 14,580 in cell, 4,859 outside w50 | **SHIP** (merged as KA in F6_R14_KA_fill) |
| BL empty address, core shared by 2-5 S1, unique legal-form match | tiny sample; inside w50 0.92-0.95 | +0.00006 (86 adds, 87%) | 153 outside w50 | pass, negligible (optional) |
| B0 (= R4) | residual too odd on train-w50 (0.10-0.37); rehearsal 0.912 | +0.00059 (reproduces R4) | already in R4 | keep R4 as is |
| C domain-form unique spaceless | 0.0005 / 0.015 | -0.00028 (35% true) | 507 | **DROP** |
| D address present, identical unique core, same city | 0.001-0.005 | -0.00021 (22% true) | 5,456 | **DROP** |
Expected France gain of key A (per-S1 exact expectation, p = 0.95 [0.85-0.99]): on our v2/v3 sets +0.0031 France (+0.00047 LB);
on v3blend_f6op +0.0022 (+0.00033 LB); on F6 +0.00064 (+0.00010 LB) — F6 already has 85% of the cell. Side finding: our France
fusion rejects ~70% of these renames even when it scores them (CE stuck at 0.84-0.87); F6 France rejects 17% of pure renames
(vs 0.7% on seen-country HOLD). Ready files: `out/adds_<set>_<variant>.parquet`, validator-PASS TSVs `out/matching_results_*_KA.tsv`.

**Candidate cascade for the final zip (smaller candidate set).** Stage-1 prune = the route's own cheap score on the full list;
matchers decide only among survivors. Measured loss = 0 everywhere it can be measured:
- US/IN (F6 + combiner A): bge listwise pnull >= 1e-4 OR zone top-3 -> 4.61 cands/S1 (US 4.58, IN 4.63; was 12.0 / 15.75);
  F6 HOLD 0 decision changes for F6's rule and for the combiner-A hybrid; every pair with F6 p >= 0.2 survives; 99.996% of
  retrieved true pairs kept; test: 100% of F6's 4,987,035 US/IN pairs and of combiner-A dry-run's 4,779,988 pairs inside.
- Our route (France v2 / US-IN ours): stage-1 LightGBM cal > 1e-3 (= LLM-scored rows): US OOF 35.4 -> 4.39/S1, India
  rehearsal 37.1 -> 4.70/S1, F0.5 0.98647 / 0.96755 unchanged, selections identical.
- France (F6 France route): exact only with F6's core-reranker test scores (labelled analog: 0 changes at pnull >= 1e-4); not
  on disk -> F6 France lists kept whole (22.1/S1) + our survivors + key blocks = 23.1/S1.
- **Built for heur/subs/matching_results_F6_R14_KA_fill.tsv: `out/candidate_pairs_F6_R14_KA_fill.tsv` = 12.79M pairs,
  7.38/S1 (F6's own file 15.26/S1), all 5,854,206 matches inside, official validator (--candidate --check-ids) PASS.**
  Regenerate for the final file with `build_candidate_pairs.py` (command in the RECIPE section; 20 s; exits 1 if any match is
  outside). Next lever: score F6's core reranker on its France lists (GPU ~30 min) -> ~5.2-5.6/S1 overall.

## Status log
- 18:30 IST started; reading round-1 code (candidates_scratch, heur/fr_heur.py). Results below as they land.
- 18:35 IST **Key A built** (rename at a unique exact address): vendor name_core is ONE token, all tokens absent from the
  country's S1 name vocabulary (not domain form, not Indic script); vendor exact address key (country|city|street|number)
  equals that of exactly one S1; vendor's address numbers ⊆ that S1's address numbers. Labelled precision (train, pairs
  OUTSIDE w50): **US 0.990 (6,114/6,174), India 0.925 (519/561)**; inside w50 US 0.998 / India 0.995. France test: 14,580
  pairs, 4,859 outside w50. Cell rate test/train per S1: US 1.05x, India 0.99x (no decoy inflation of this cell in test).
- 18:36 IST **Big side finding**: on France, F6 selects 88% of the in-w50 key-A pairs and 80% of our out-of-w50 ones, but
  our France models select only ~30% of in-w50 key-A pairs (F3 29.8%, v2 29.8%, v3_blend 29.4%; v3_blend_f6op 65.3%).
  Our France fusion rejects ~6.8k renames it sees, on top of the 4.9k it never sees. Diagnosis running.
- Dead keys (train precision outside w50 far below 0.8): domain-form spaceless unique (US 0.0005, IN 0.015), vendor with
  address + identical unique core + same city (0.001-0.005). Empty-address unique core (= R4) outside w50: US 0.10, IN 0.37
  on train-w50 residual (but R4 passed the stock-e5 India rehearsal at 90.8%; the train-w50 residual is tiny and odd).
- 18:39 IST **India-rehearsal gate (real labels, base 0.96755)**, additions merged with existing selections first, one parent
  per vendor, cap 11:
  | key | added pairs | precision of added | F0.5 delta |
  |---|---|---|---|
  | **A** outside candidates | 317 | **0.984** | **+0.00021** PASS |
  | **A** all non-selected (also overrides in-candidate rejections) | 365 | 0.986 | +0.00025 PASS |
  | A-loose (any #tokens, no number check) | 349 | 0.920 | +0.00018 |
  | B0 (=R4) outside candidates | 1,073 | 0.912 | +0.00059 (reproduces R4) |
  | BL (empty address, core shared by 2-5 S1, unique legal-form match) | 86 | 0.872 | +0.00006 PASS (tiny) |
  | C domain-form unique spaceless | 306 | 0.353 | -0.00028 FAIL |
  | D address present, identical unique core, same city | 192 | 0.224 | -0.00021 FAIL |
- 18:40 IST **France key-A addition files READY** (`out/adds_<decision set>_<variant>.parquet`, columns s1_id, cand_id,
  key, in_w50, in_f6cands; already merged-checked against that set: existing selections first, one parent per vendor, cap 11).
  Expected France dF0.5 = per-S1 exact enumeration, selected pairs assumed true, each added pair true w.p. p
  (p=0.95 central; 0.85 / 0.99 bounds):
  | decision set (heur/subs) | variant | pairs added | exp dFrance (0.85 / **0.95** / 0.99) | exp dLB @0.95 |
  |---|---|---|---|---|
  | oursV2_R14 | outside_w50 (never scored) | 4,854 | +0.00074 / **+0.00135** / +0.00159 | +0.00020 |
  | oursV2_R14 | all_nonselected (+6,816 in-w50 rejected by our fusion) | 11,670 | +0.00168 / **+0.00311** / +0.00369 | +0.00047 |
  | v3blend_R14 | outside_w50 | 4,854 | +0.00073 / **+0.00134** / +0.00158 | +0.00020 |
  | v3blend_R14 | all_nonselected | 11,709 | +0.00168 / **+0.00311** / +0.00369 | +0.00047 |
  | v3blend_f6op_R14 | outside_w50 | 4,853 | +0.00071 / **+0.00131** / +0.00155 | +0.00020 |
  | v3blend_f6op_R14 | all_nonselected | 8,220 | +0.00122 / **+0.00222** / +0.00263 | +0.00033 |
  | F6_R14 (and F6_R134) | outside_w50 | 958 | +0.00017 / **+0.00030** / +0.00035 | +0.00005 |
  | F6_R14 (and F6_R134) | all_nonselected | 2,133 | +0.00036 / **+0.00064** / +0.00075 | +0.00010 |
  Evidence the in-candidate rejections are wrong (not France-specific decoys): US/IN train key-A pairs INSIDE w50 are
  99.8% / 99.5% true; in the India rehearsal the key-A pairs the unseen-country model saw are 99.8% true (901) and the
  48 it rejected were 48/48 true; the rejected France pairs have the same shape (invented one-word brand at the exact
  address of an unrelated-name S1, e.g. "Nexorbiwex" @ 250 Avenue Antoine Nicolas Magret, Calais for "Chasse Amis SARL")
  and a positive LLM logit (98.4% > 0, median 1.6; India-rehearsal renames median 3.2) but CE stuck at 0.84-0.87.
  F6 selects 88% of these in-w50 pairs; 9,572 of the 44,488 F6-only France pairs (vs F3) are key-A pairs.
  RECOMMENDATION: ship `all_nonselected` on top of whichever France set is used (merge = concat + unique).
- 18:50 IST **Submission-ready files (validator PASS with --check-ids)** = base heur/subs file with France rows + key-A
  `all_nonselected` additions (US/IN rows byte-identical to the base; one parent per vendor and cap 11 asserted):
  | file (agents/r2/recall/out/) | France pairs/S1 | added | exp dLB (p=0.95) | md5 |
  |---|---|---|---|---|
  | matching_results_v3blend_f6op_R14_KA.tsv | 3.343 | 8,220 | +0.00033 | 92b08ff91f593603db0af210e76d1edb |
  | matching_results_v3blend_R14_KA.tsv | 3.306 | 11,709 | +0.00047 | 7a82bf0b320985dd5a792fc2f0267b41 |
  | matching_results_oursV2_R14_KA.tsv | 3.306 | 11,670 | +0.00047 | 326335159df1c356c2d6c4408bbe6b9f |
  | matching_results_F6_R14_KA.tsv | 3.309 | 2,133 | +0.00010 | 4568eeb4d51867c856fe859da31521b0 |
  Why the rehearsal (not the train-w50 residual) is the right precision analog for France: key-A coverage by the
  retriever is 66.7% on France (w50) vs 73.6% in the India rehearsal (stock e5) vs 87-94% on train w50; the rehearsal's
  out-of-candidate key-A pairs are 98.1% true (1224-pair universe cell). Same for B0/R4: France w50 coverage 95.8%, rehearsal
  83.9% (outside-candidate P 0.912), train w50 99.8% (a tiny odd residual, P 0.10-0.37) -> R4's rehearsal validation stands.
  Note for whoever uses heur/build_variant.py: `pl.concat([...]).unique()` there does not maintain order, so "existing
  selections first" in the later one-parent/cap step is not guaranteed (harmless for R4; my files do not rely on it).
- 18:55 IST **Cascade for F6's US/IN rows (measured)**: stage-1 = F6's own listwise bge-reranker-v2-m3 score computed on
  the full retrieval list, pnull = exp(ce)/(sum_list exp(ce)+1); survivors -> F6 LightGBM + vendor rule with p2 recomputed
  among survivors. F6 HOLD (labels, 6.75M rows): **pnull >= 1e-4 -> 0 decision changes, F0.5 identical; test 4.49 cands/S1
  (US 4.50, IN 4.47) vs 14.06 now (US 12.00, IN 15.75); 100.000% of F6's 4,987,035 selected US/IN test pairs retained.**
  pnull >= 1e-3: 4.20/S1, 0 changes, 100% retained. pnull >= 0.01: 3.88/S1, 4 changes on HOLD (-0.000004), 100% retained.
  top-1 per vendor only: 5.79/S1 but 2,336 HOLD changes (-0.0017) -> rejected. (Details + recipe in the final section.)

## CANDIDATE CASCADE for the final zip's candidate_pairs.tsv (measured; recipe below) — 19:05 IST
Principle: every route computes its features on its full retrieval list (stage-1 features), then a stage-1 score prunes
the list; the route's matcher (LightGBM + decision rule, combiner, rules) only ever decides among survivors;
candidate_pairs.tsv = union of all routes' survivors + the exact-key blocks the rules use. Loss = decisions that change when
the matcher runs on survivors only (p2/margins recomputed among survivors) — measured on labels, then coverage on test.

### Measured
| route / check | stage-1 rule | cands per S1 (test) | labelled loss | test coverage of final selections |
|---|---|---|---|---|
| US/IN, F6 matcher (p>=.5, margin .3) | bge-v2-m3 listwise pnull >= 1e-4 | US 4.50, IN 4.47 (F6 now: 12.00 / 15.75) | F6 HOLD 6.75M rows: 0 decision changes, F0.5 identical | 4,987,035 / 4,987,035 F6 US/IN pairs (100%) |
| US/IN, **combiner-A hybrid** (zone: A p>=.65 m .4; rest F6) | pnull >= 1e-4 OR (zone record & bge rank <= 3) | US 4.58, IN 4.63 | F6 HOLD IDX 4.21M rows: 0 changes (+0/-0), 99.996% of retrieved true pairs kept | dry-run A decisions 4,779,988 / 4,779,988 (100%); all Qwen-scored zone pairs kept |
| France, F6 France matcher (core_noce, p>=.6, m 0) | core-name bge pnull >= 1e-4 | est. ~7 (test core scores NOT on disk) | labelled analog (same matcher on US/IN HOLD): 0 changes (pn>=1e-3: 3 changes) | needs F6 France core test scores |
| France, F6 lists without core scores (fallback) | none (F6 canonical lists as listed by F6) | 22.1 | exact (no pruning) | 100% |
| France, our route (v2; used by "fill") | stage-1 dense LightGBM cal>1e-3 (= the LLM-scored subset) | 6.51 | India rehearsal: all 387,863 selected pairs inside the 4.70/S1 subset (vs 37.1), F0.5 0.96755 unchanged; round-1 US OOF 4.39/S1 unchanged 0.98647 | 100% of v2/v3 selections |
| France exact-key blocks | R4 (18,147 pairs), key A (14,580 pairs) | 0.13 | rules' own gates | 100% of R4/KA adds |
| rejected: bge raw-list pnull as France stage-1 | pnull>=1e-4 on F6's non-canonical v1 lists | France 10.1-12.9 | — | misses 126-319 F6 France selections -> not exact |
| rejected: top-1 per vendor (US/IN) | bge rank 1 | 5.79 | 2,336 HOLD changes, -0.0017 | — |

**Built now for the current best file** `heur/subs/matching_results_F6_R14_KA_fill.tsv`:
`agents/r2/recall/out/candidate_pairs_F6_R14_KA_fill.tsv` (md5 2add61ecfbf3713a822de91377f474af) = US 4.58 / IN 4.63 /
France 23.12 per S1, **7.38 per S1 overall (F6's own file: 15.26)**, 12,791,216 pairs; all 5,854,206 matched pairs inside;
official validator with --candidate --check-ids: PASS. If F6's France core-reranker test scores (qi, di, ce on F6's canonical
France lists) become available, `--fr-core` prunes France to ~7/S1 -> ~4.9/S1 overall (same zero-change rule).
Only usin_combo's ADD (#14c, failed its gate on top of A) would need more: 8.2% of its 14,931 adds lie outside these survivors.
- 19:09 IST our route re-verified (my code, labels): US OOF 35.40 -> 4.39 cands/S1 (stage-1 survivors = rows the LLM scored,
  stage-1 dense LightGBM cal > 1e-3), F0.5 0.98647 -> 0.98647, selections identical; India rehearsal 37.13 -> 4.70/S1,
  0.96755 -> 0.96755, identical. F6 HOLD: every pair with F6 p >= 0.2 survives pnull >= 1e-4 (100.0000%), which is the
  sufficient condition for F6's rule (p >= .5, p - p2 >= .3) to be unchanged; retrieved true pairs kept 99.996% (1e-3: 99.975%).
  Threshold robustness: pnull 1e-4 and 1e-3 both give 0 changes (4.61 vs 4.35 US/IN cands/S1); below 1e-4 the count jumps
  (1e-5: 13.7/S1) because non-matching candidates cluster at pnull 1e-5..1e-4 -> keep 1e-4 (not lower).

### RECIPE — regenerate the final zip's output/candidate_pairs.tsv (exact commands)
Script (standalone, reads only primary artifacts; reproduces my file byte-for-byte, md5 2add61ec...):
`~/amlc_ws/agents/r2/recall/build_candidate_pairs.py`
```
cd ~/amlc_ws/agents/r2/recall && POLARS_MAX_THREADS=8 ~/amlc_cpu/bin/python build_candidate_pairs.py \
   --matching <FINAL matching_results.tsv> --out <zip>/output/candidate_pairs.tsv --tau 1e-4 --stats <zip>/output/candidate_stats.json
python3 ~/amlc_ws/raw/utils/validate_submission.py --matching <FINAL>.tsv --candidate <zip>/output/candidate_pairs.tsv \
   --test-dir ~/amlc_ws/raw/dataset/test --check-ids
```
(20 s, 9 GB RAM.) Inputs it reads: raw test TSVs (row order = F6's qi/di), F6 bge listwise test scores
`f6/models/reranker_bgerr_full/test_ce.parquet`, F6's own candidate lists (France rows) from
`amlc-scored/v2_F6_0.98725/team_submission.zip`, our France table `fv2/tables/cands_fr_test_mx_ce_q35.parquet` (LLM-scored
rows), `f2/norm_v2/t1,t2,t3.parquet` (R4 and key-A blocks). It exits 1 and prints examples if ANY matched pair is outside
the candidates — run it on the exact final file (e.g. after combiner A / prior / ADD are merged). If it fails:
(1) combiner-A's zone rule changed -> update the zone expression (lines "zone"); (2) usin_combo ADD shipped -> its adds
come from our US/IN route (8.2% outside F6 survivors): add our US/IN stage-1 survivors (needs the dense_ft stage-1 test
probs from the box) or drop those adds; never lower tau below 1e-4 (count jumps to ~14/S1).
Optional France shrink: if F6's core-name reranker is scored on F6's canonical France lists (GPU, ~30 min for 5.73M pairs;
f6plus already holds the rebuilt lists `f6plus/work/fr/dense_pairs.parquet`), pass `--fr-core <qi,di,ce parquet>`:
France drops from 22.1 to ~6-8 F6 pairs/S1 (+ our 6.5 + keys, overlapping) -> ~5.2-5.6/S1 overall; labelled analog of
that prune = 0 changes (above). Without it France stays exact at 23.1/S1.
Pipeline change to document (makes the file "the set the matchers decide on"): in F6's predict2.py, after all add_ce(...)
listwise features are computed on the full retrieval lists, keep only rows with bge pnull >= 1e-4 (or zone top-3) before
`bst.predict` / decide_m; in our France predict, restrict mech_run predict to the LLM-scored rows. Both are verified
decision-neutral above (HOLD / US OOF / India rehearsal), so the shipped matching_results.tsv does not change.

### Ready-to-paste text for the documentation (§3 Candidate Generation)
"Blocking is a cascade. Stage 0 retrieves by dense nearest-neighbour search per record (fine-tuned multilingual-e5-small,
top-20 within 0.15 cosine of the best; for France additionally our e5-large w50 lists, top-30 full text + top-10 name per
S1) plus two exact hash-join keys for the unlabelled country (vendor without address whose name core is unique among the
country's S1; one-word invented name at the exact address of exactly one S1). Stage 1 prunes each list with a cheap
score computed on the full list (listwise bge-reranker probability with a null option >= 1e-4; for our France route a
LightGBM on retrieval/string features, p > 1e-3). Only stage-1 survivors are scored by the final matchers.
Candidate pairs: 12.79M = 7.38 per S1 (US 4.58, India 4.63, France 23.1), versus 26.4M (15.3/S1) before the prune; the
prune changes no decision on labelled hold-out data (0 of 747,847 accepted pairs; 99.996% of retrieved true pairs kept)."
- 19:12 IST **Caveat check on the KA merge into F6 (labelled, F6 HOLD)**: 2,074 of the 2,133 KA adds to F6 are pairs F6
  LISTED and rejected (only 59 unlisted). On seen-country HOLD F6 rejects just 0.7% of key-A pairs, and those rejections are
  informative (pure renames 52-58% true, 31 pairs; typo-like vendor names, rapidfuzz >= 60 to the S1's own name: 30-75% true,
  10-16 pairs — mostly generator typo-decoys, e.g. "Ferrayx Private Inc." vs S1 "Ferrari Private Inc"). On France F6 rejects
  17% of pure-rename key-A pairs but <1% of typo-like ones: the pure-rename excess is unseen-country shift (same pattern as
  our France model's 70% rejection and the India rehearsal, where the unseen-country model's rejected key-A pairs were 48/48
  true); mixture estimate for the France pure-rename adds P ~ 0.97. The typo-like adds are F6's "informed" kind -> optional
  refinement: drop the 24 typo-like KA adds (`out/KA_F6_typolike_to_drop.parquet`; refined add list
  `out/adds_F6_R14_all_nonselected_sim60.parquet`, 2,109 pairs). Effect ~+0.00001 France: negligible either way; the KA
  estimate for F6 (+0.0001 LB) stands.
