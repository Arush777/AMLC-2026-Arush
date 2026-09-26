# DELIVERED: FR-A (France combiner on F6's France model) — f6plus, 26 Sep 2026 ~19:58 IST

File: /home/arush/amlc_ws/agents/r2/f6plus/out/fr_A_decisions.parquet  (s1_id, cand_id) — 861,434 pairs, all France S1 (absent S1 = empty).
Built as: F6's submitted France decisions; the 263,613 France "zone" records (rebuilt F6 core_noce p1 in [0.005, 0.995) or p1 >= 0.5 with
p1 - p2 < 0.3) are re-decided by the France-variant combiner (LightGBM on F6 core_noce p + bg_core reranker feats + Qwen3.5 xw-q35-pr
logit on the top-3-by-p candidates), rule (t 0.6, m 0.4) = its in-domain TUNE rule; joint caps 5 S2 / 6 S3 per S1.
Mean of the two HOLD half-models (models: work/models_FR/FR_train{TUNE,REPORT}.txt). Zone combiner p: out/fr_FR_zone_p.parquet.

## Rebuild fidelity
F6's France p rebuilt from F6's code (fr_canon -> v1 norm/texts -> e5-small-ft top-20/0.15 -> BM25 -> v1 features -> bg_core reranker ->
core_noce LGBM, rule 0.6/0): 855,208 pairs vs F6 submitted 855,255, common 854,829, Jaccard 0.9991. All F6 pairs are in the rebuilt candidates.

## Gates (real labels, F6 HOLD, F6's P2 protocol eb/IDX; 17.3k HOLD S1 seen in Qwen training excluded)
| gate | measure | result |
|---|---|---|
| in-domain | core_noce (0.6, 0) REPORT 0.98580 -> combiner hybrid (0.6, 0.4) 0.98938 | +0.00358 (PASS) |
| control | same combiner without Qwen | +0.00073 |
| transfer US->IN | combiner fit on US S1 only, India both halves: 0.98607 -> 0.98980 | +0.00373 (in-country +0.00439) PASS |
| transfer IN->US | combiner fit on India S1 only, US both halves: 0.98567 -> 0.98724 | +0.00157 (in-country +0.00244) PASS |

## Test (France) changes vs F6 France
+14,430 / -8,251 pairs (22,681 = 2.65% of F6's 855,255). pairs/S1 3.3202 (F6 3.2964); empty S1 5.81% (F6 5.83%);
S1 with k>=6: 9.8% (F6 9.6%; generator 11%).
Qwen pairs: 551,716 zone top-3 pairs (284,712 from T1 fr_test scores, 267,004 newly scored).
Label-free caution: 1,174 added pairs have a vendor-added FR decoy word (participations/holding/distribution/associes); 64 of them also
differ in house number (R1-like) -> apply R1 on top.
LB: submission #1 (A + U1 + F6-based France incl. this) scored 0.98922 (coordinator's estimate 0.98915).
