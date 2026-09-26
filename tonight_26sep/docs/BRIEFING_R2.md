# AMLC 2026 — round-2 briefing (facts only), 26 Sep 2026 ~18:45 IST

Read /home/arush/amlc_ws/agents/BRIEFING.md first (competition, data facts, round-1 state). This file adds what was MEASURED
since. Target: LB > 0.9903 (current top of the leaderboard). Deadline 27 Sep 23:59 IST. Only the user submits.

## Score arithmetic (exact)
LB = 0.3827·US + 0.4675·IN + 0.1498·FR. F6 (teammate, team best) = 0.98725 with its US/IN part = 0.84179 (US/IN ≈ 0.990).
Our 0.98683 file = F6's US/IN rows + our France model F3 → France F3 = 0.96802; F6 France = 0.971 (F6 − F3 = +0.0028 France,
measured exactly on the LB). LB noise is negligible (paired public-split noise ≈ 0.00002). 0.9903 needs e.g. France 0.989 with
US/IN 0.990, or US/IN +0.002 with France 0.980.

## Measured since round 1 (real labels unless stated)
- India rehearsal = unseen-country test: train on US only, score India with labels (Q_India recipe, 120,228 India S1, baseline
  0.96755; perfect decisions on the same candidates 0.9878; half of the misses are candidates never retrieved).
  * Noise-word strip (remove label-free India honorifics Sri/Shri/Smt/M/s/Mr/Dr from the vendor name before the LLM judge
    scores the pair): 0.97117 (+0.0036). France analog is small: only `et`, `associes` qualify; 26,693 France pairs changed.
  * Hedge blend (logit 0.8·Qwen3.5-fusion + 0.2·no-LLM fusion): +0.0027 alone; with the noise strip 0.97210 (+0.0046).
  * Rule tests on the model's actual selections: R1 (vendor adds a decoy-only word AND house number +1..21 on the same street):
    safe (0% true in US/IN labels even for strong models). R2 (identical name, house number shifted by +{1,2,3,4,5,7,9,11,13,21}):
    FAILED — the model's selected pairs in that cell are 93.8% true → −0.00094. R4 (add a no-address vendor whose name core
    matches exactly one S1 of its country): PASSED, 1,330 added pairs 90.8% true → +0.00062.
  * Mechanism-anchored LoRA continuation of the US-only judge (US replay + honorific twins + India decoy-recipe anchors):
    FAILED — honorific AUC .979 → .987 but India AUC .98908 → .98672 (judge became too eager: decoys > 0 rose 13.5% → 22.6%).
  * T4 (judge continued on India pseudo-labels from two-teacher agreement): stopped before result (low prior).
- France v2 = F3 recipe with the Qwen3.5 judge instead of Qwen3-4B: France-route CV (US/IN rows) 0.98913 vs F3 0.98909.
  France LB effect unknown (not yet submitted).
- F6 (teammate's model) artifacts NOW ON DISK (~/amlc_ws/f6/models/): weights of its e5-small retriever, v1 CE, listwise
  bge-reranker-v2-m3 (US/IN), e5-base name/address rerankers, France core-name bge reranker, LightGBM US/IN (64 feats, gain
  93% on the bge listwise `pnull` score) and France matchers; per-pair TEST reranker scores (`*/test_ce.parquet`: qi, di, ce;
  qi = test vendor row in concat(test_source2, test_source3) order, di = test_source1 row order — verify before use); labelled
  validation predictions `lgbm_*/v_scores.parquet` (qi, di, src, label, grp, country, p; HOLD rows labelled, D_v = decoy
  vendors). F6's code/docs: ~/amlc_ws/amlc-scored/v2_F6_0.98725/f6code/ (src/v1, src/v2, RESULTS.md, EXPERIMENTS.md).
  F6 decides per VENDOR: best candidate S1 if p ≥ 0.5 and p − p2 ≥ 0.3, caps 5 S2 / 6 S3 per S1.
  * On F6's labelled HOLD probabilities: our S1-centric exact expected-F0.5 decoder is WORSE than F6's vendor rule
    (US −0.00044, India −0.00071); union of both +0.0001/+0.0002; margin 0 instead of 0.3 +0.0005 US (not trusted: the
    margin protects against test's doubled decoy density, which this check does not simulate).
  * F6's test-time 64 string features / index maps are NOT on disk (only in its work dir), so F6's final test probabilities
    cannot be recomputed without rebuilding its v1 feature pipeline from code.
- Rules applied to F6's France: R1 21 pairs, R4 +1,171, R3 (same-address category-word swap, untestable on labels) 5,348 pairs.
- Test-only decoy fact: same-street near-duplicates at house number +k are ~2x (up to ~15x for near-identical clusters) more
  frequent in test than train in every country.
- Label-free France checks that WORK: model-level count histogram vs the generator invariant; France-only LB probes (US/IN
  fixed = F6). Checks that FAIL: a model's own expected F0.5, matching France pair counts to 3.46/S1, naive latent-class EM,
  synthetic French bench, train pattern rates.

## Submission-ready files (validator PASS; all = F6 US/IN rows + a France variant), ~/amlc_ws/heur/subs/
- matching_results_oursV2_R14.tsv (v2 + R1 + R4), est LB 0.9872–0.9880
- matching_results_v3blend_R14.tsv (+ hedge blend), est 0.9874–0.9883
- matching_results_v3blend_f6op_R14.tsv (+ F6 second opinion: add F6-selected pairs with blended p ≥ 0.3), est 0.9874–0.9887
- matching_results_F6_R14.tsv / _R134.tsv (F6's France + rules), est 0.98731 / ≈0.9880 (R3 unvalidated)

## Resources now
GPU0 and GPU1 free (RTX PRO 6000 96 GB each; Qwen3.5-4B LoRA ≈ 100–145 pairs/s training, 300–500 pairs/s scoring; a bge-m3
cross-encoder is ~10x faster). 64 CPU cores / 122 GB RAM (shared). AWS box 16 vCPU (ssh amlc-box; rules in inbox 003 §C).
Pinned CPU env ~/amlc_cpu (lightgbm 4.7.0, polars, pandas, rapidfuzz); GPU env ~/amlc_venv (torch 2.9.1, transformers 5.17,
peft 0.21, fla). Job script for Qwen3.5 train/score: ~/amlc_ws/code/q35_fr_job.py (+ run_job.sh). France model pipeline:
~/amlc_ws/fv2/run_v2.sh (mech_run.py train/predict, ~12 min). India rehearsal fusion re-runs: see ~/amlc_ws/gates/noise/
(run_loco.log, R/) — ~7 min per LOCO run; blend evaluator: agents/ideas/ensemble_integration_scratch/blend_members.py.
