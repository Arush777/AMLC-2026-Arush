# f6plus — improving on F6 with its weights/scores (round 2)

Status: IN PROGRESS (interim numbers are appended as they arrive).

## Verified facts (18:25 IST)
- F6 test index maps VERIFIED: qi = row of concat(test_source2, test_source3) (9,969,589 rows), di = row of test_source1.
  All 4,987,035 F6 US/IN submitted pairs are in test_ce candidates (100%) and 99.99%/99.98% (US/IN) are the bgerr rank-1 candidate;
  France 99.99% in (non-canonical) candidates, 99.16% bgerr rank-1 (France came from the canonicalised rebuild).
- F6 HOLD maps VERIFIED: di = row of train_source1 (raw order); pool qi = F6 pool records in (train_source2 ++ train_source3) raw order
  (split.py seed-42 split reproduced). v_scores labels reproduced 100% (6,750,263 rows).
- F6's P2 evaluator ported (same polars 1.44.2 hash/sample): F6 f_bg_spec at its rule (t 0.5, m 0.3) REPORT 0.99023 (F6 doc: 0.99022),
  base t 0.65 REPORT 0.98993 (F6 doc: 0.98995). Evaluator is faithful.
- F6 HOLD loss (REPORT+TUNE, IDX): 8,118 true-top-1 rejected (oracle fix +0.0034), 7,262 outranked (+0.0029), 2,305 decoys accepted (+0.0016),
  459 wrong-S1 accepts. 95%+ of errors sit in 3% of records (p in [0.005, 0.995) or low margin).

## Ideas + reasoning (written before results)
1. **US/IN: F6 x Qwen3.5 judge, score level, only where F6 is unsure (main bet).** F6's US/IN LGBM is 93% one feature (bge listwise
   pnull); its remaining errors are concentrated in ~3-8% of vendor records (p in [0.005, 0.995) or low margin). Our Qwen3.5 judge
   (xw-q35-pr, pointwise AUC 0.998) is a different model family; a second-stage combiner on F6's p + CE features + Qwen features,
   trained on F6's labelled HOLD (TUNE half) and scored under F6's own P2 protocol on the REPORT half, is directly measurable.
   Test cost is bounded: Qwen only on test records in a CE-defined zone (top-1 bge pnull in [0.001, 0.999) or low bge margin),
   top-3 bge candidates = 1.07M pairs (~40 min on one GPU). Contamination control: HOLD S1s/pairs seen in xw-q35-pr training
   (17.3k of 220.7k HOLD S1) are excluded from training and evaluation. Control arm: same combiner without Qwen features (separates
   "refit on HOLD" from "Qwen adds information").
2. **US/IN test needs F6's p for the zone** (combiner input). F6's test features are not on disk, but the v1 feature code is small; the
   zone records' features can be rebuilt (norm tables refit on ENC+MT pairs, e5-small-ft cosines, BM25, rapidfuzz) and verified by
   reproducing F6's submitted decisions. Fallback: a combiner without F6 p (CE features + F6 accept flag + Qwen) — also measured.
3. **France: rebuild F6's France p exactly** (fr_canon -> v1 norm/texts -> e5-small-ft top-20/0.15 -> BM25 -> features -> bg_core
   reranker -> core_noce LGBM), verified against F6's 855,255 submitted France pairs. That enables a score-level F6 x ours France
   blend (union of candidates, averaged probabilities) and a Qwen second opinion on F6's unsure France pairs. France has no labels:
   only label-free sanity checks (count histogram vs generator invariants), and it must go to an LB probe to be trusted.
4. Not pursued: retraining F6's rerankers/LGBM (hours, and F6's lists/features are not on disk); decoder swaps on F6 p (already
   measured by the team as worse or +0.0001).

## RESULT 1 (18:45 IST) — US/IN F6 x Qwen3.5 combiner on F6 HOLD, P2 eb/IDX (F6's own protocol), measured
Setup: 203,380 HOLD S1 scored (17,302 HOLD S1 seen in xw-q35-pr training removed from training AND evaluation; LLM-train pairs removed).
Zone = records whose top-1 bge-listwise pnull is in [0.001, 0.999) or pnull1 >= 0.3 with pnull1 - pnull2 < 0.5 (computable on test);
Qwen3.5 (xw-q35-pr) scores on the top-3 bge candidates of zone records. Combiner = LightGBM (31 leaves, 400 rounds) cross-fitted by S1 half
(model trained on TUNE-S1 pairs predicts REPORT-S1 pairs and vice versa); outside the zone F6 p is kept; F6's vendor rule (best S1,
p >= t, p - p2 >= m, caps 5/6) with (t, m) chosen on TUNE, reported on REPORT.

| arm | features | TUNE-best rule | TUNE | REPORT (mix) | REPORT US | REPORT IN | vs F6 REPORT |
|---|---|---|---|---|---|---|---|
| F6 as submitted | - | (0.50, 0.30) | 0.99060 | 0.99029 | 0.98998 | 0.99055 | - |
| A0 control | F6 p + CE feats, NO Qwen | (0.65, 0.40) | 0.99092 | 0.99058 | 0.99071 | 0.99047 | +0.00029 |
| **A** | F6 p + CE feats + Qwen | (0.65, 0.40) | 0.99189 | **0.99174** | 0.99138 | 0.99202 | **+0.00144** |
| A at F6's rule | same | (0.50, 0.30) | 0.99157 | 0.99155 | - | - | +0.00126 |
| B (no F6 p) | CE feats + F6-accept flag + Qwen | (0.70, 0.40) | 0.99162 | 0.99131 | 0.99064 | 0.99187 | +0.00102 |

Reading: Qwen adds +0.00115 over the no-Qwen refit (A vs A0). +0.00144 US/IN = +0.0012 LB if it transfers.
Test deployment: Qwen on 1.07M test zone pairs running (GPU1); F6's exact test p for zone records being rebuilt (for arm A);
arm B needs no rebuild (fallback).

## RESULT 2 (19:00 IST) — deployment checks for arm A
- **F6's exact US/IN test p rebuilt** for the 598,486 zone records (3,202,844 candidate pairs) from F6's v1 feature code (norm tables refit
  on ENC+MT pairs: translit 1,498 tokens, state map 2,380 entries; e5-small-ft cosines; BM25; rapidfuzz; F6's lgbm.txt).
  Verification: F6's rule (0.5, 0.3) on the rebuilt p reproduces F6's submitted decisions on 99.96% of zone pairs
  (F6 accepted 325,865; rebuilt 325,951; common 325,253).
- **Deployed decision = hybrid**: non-zone records keep F6's decisions; zone records are re-decided on the combiner p with (t, m); joint caps 5/6.
  HOLD REPORT (F6 = 0.99029), rule sensitivity (TUNE in brackets):

| t \ m | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|
| 0.50 | 0.99138 | 0.99155 | 0.99159 | 0.99161 |
| 0.55 | 0.99165 | 0.99168 | 0.99167 | 0.99171 |
| 0.60 | 0.99171 | 0.99178 | 0.99176 | 0.99178 |
| **0.65** | 0.99171 | 0.99174 | **0.99176** [0.99187] | 0.99176 [TUNE-best 0.99189] |
| 0.70 | 0.99168 | 0.99170 | 0.99171 | 0.99172 |
| 0.75 | 0.99169 | 0.99169 | 0.99171 | 0.99172 |
| 0.80 | 0.99163 | 0.99163 | 0.99163 | 0.99166 |

  Flat plateau (+0.0013 to +0.0015 over t 0.55-0.8, m 0.2-0.5): not knife-edge. Chosen (0.65, 0.4).
  HOLD changes at (0.65, 0.4): +3,088 pairs (89.8% true), -2,176 pairs (41.4% true; 1,009 decoys, 266 wrong-S1).
- Capacity check: 63 leaves / 800 rounds gives REPORT 0.99166 (vs 0.99174): no gain from a bigger combiner; F6-accept flag as an
  extra feature: 0.99164 (no gain).
- Files for postproc (inbox): F6 rebuilt test p for zone pairs + per-S1 F6 accepted counts.
- **Cross-country robustness of arm A** (combiner trained on ONE country's HOLD pairs, evaluated on the other country, both halves,
  hybrid rule (0.65, 0.4)): US-only -> India: F6 0.99076 -> 0.99191 (+0.00114; in-domain +0.00144); India-only -> US: F6 0.99007 -> 0.99068
  (+0.00061; in-domain +0.00128). Gain survives a country shift of the combiner (48-79% retained), so it is not a same-country artifact.

## France plan + PRE-REGISTERED gates (written 19:04 IST, before any France result)
Idea: the same mechanism as arm A, on F6's France model. Base = F6's France p (core_noce LGBM on the canonicalised rebuild + bg_core
reranker), rebuilt exactly; combiner (core_noce p + bg_core CE feats + Qwen3.5 on top-3 of p-zone records) trained on US/IN HOLD with
core_noce's HOLD p; France zone records re-decided, non-zone keep F6's France decisions. No France labels: gates are in-domain, transfer and
label-free only; a pass makes it an LB-probe candidate, not a validated win.
- G-FR1 (HOLD in-domain): hybrid combiner beats core_noce's own rule (0.6, 0) on HOLD REPORT by >= +0.001 (rule chosen on TUNE).
- G-FR2 (combiner country transfer): trained on one country, evaluated on the other: gain > +0.0005 in BOTH directions.
- G-FR3 (rebuild fidelity): rebuilt F6 France decisions vs F6's submitted France pairs: Jaccard >= 0.99.
- G-FR4 (France label-free sanity): pairs/S1 in [3.25, 3.50]; empty-S1 share in [4.5%, 7.0%]; changed pairs <= 5% of F6 France pairs;
  no mass moving to k >= 7.
- **What arm A changes on HOLD** (hybrid, 0.65/0.4): adds 3,088 pairs = 2,444 of F6's "true S1 ranked first but rejected" (F6 p median 0.36,
  Qwen logit median +4.0) + 272 outranked true pairs + 316 false; removes 2,176 = 1,009 accepted decoys + 266 wrong-S1 (Qwen median -0.86,
  F6 p median 0.66) and 901 true pairs (Qwen median +1.4). I.e. Qwen confirms F6's under-confident true pairs and vetoes decoys F6 accepted.

## RESULT 3 (19:28) — arm A DELIVERED: out/usin_A_decisions.parquet
F6 US/IN decisions with the 598,486 zone records re-decided (rule 0.65/0.4; 1,072,328 Qwen pairs). Test changes: US +3,594/-5,173,
India +10,168/-7,917; pairs/S1 US 3.3822 (F6 3.3846), IN 3.3889 (3.3861); empty-S1 share unchanged (5.77%/5.74%).
postproc inbox: f6plus_usinA_combiner_test_p_zone.parquet (combiner test p), f6plus_F6_test_p_usin_zone.parquet (F6 rebuilt p).

## RESULT 4 (19:40) — France-variant combiner gates (real labels, HOLD): PASS
G-FR1: core_noce (0.6, 0) REPORT 0.98580 -> combiner hybrid (0.6, 0.4) 0.98938 (+0.00358); no-Qwen control 0.98653 (+0.00073).
G-FR2: US-only -> IN +0.00373 (in-country +0.00439); IN-only -> US +0.00157 (in-country +0.00244). Both directions pass.

## RESULT 5 (19:58) — France DELIVERED: out/fr_A_decisions.parquet (LB-probe candidate, not a validated win)
- G-FR3 rebuild fidelity: rebuilt F6 France decisions vs F6 submitted: Jaccard 0.9991 (854,829 common of 855,208 / 855,255). PASS.
- France zone: 263,613 records (p1 in [0.005,0.995) or low margin on rebuilt core_noce p); Qwen on top-3 by p = 551,716 pairs
  (284,712 from T1 fr_test scores, 267,004 newly scored). Rule (0.6, 0.4) = in-domain TUNE rule of the France-variant combiner.
- Changes vs F6 France: +14,430 / -8,251 pairs (2.65% of 855,255). G-FR4: pairs/S1 3.3202 (F6 3.2964) PASS; empty 5.81% (5.83%) PASS;
  changed <= 5% PASS; k>=7 S1 8,288 -> 8,533 (+245; k>=6 share 9.6% -> 9.8% vs generator 11%) - small shift, flagged.
- Label-free QA: added pairs with a vendor-added FR decoy word (participations/holding/distribution/associes) = 1,174 (8.1%); 64 of them
  also differ in house number (R1-like, R1 validated 0% true on US/IN labels) -> run postproc R1 on top. Removed pairs: 22% vendor has no
  address (ambiguous ones dropped).

## Verdicts
- US/IN arm A (F6 x Qwen3.5 combiner in F6's unsure zone): WIN on real labels, HOLD REPORT +0.00147 (0.99029 -> 0.99176), flat rule
  plateau, survives country transfer. Delivered (out/usin_A_decisions.parquet). Expected LB +0.0012 if it transfers.
- France-variant combiner: gates PASS on real labels (+0.00358 in-domain, transfer +0.00373 / +0.00157) and label-free sanity; delivered
  as an LB-probe candidate (out/fr_A_decisions.parquet). France effect unknown until probed.
- Not done: F6 x ours France score-level blend (no way to validate; superseded by the gated combiner).
