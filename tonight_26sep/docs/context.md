# AMLC 2026 — handoff context (26 Sep 2026, ~20:05 IST)

Written by the outgoing Claude session (GPU box `big-machine`) for the session that takes over. Everything below was verified
in that session; numbers are real-label measurements unless marked *estimate* or *label-free*.

## 0. TL;DR
- **Best LB so far: 0.98922** — submission #1, submitted ~19:50 IST 26 Sep. Pre-submission estimate was 0.98915, so the
  extrapolation is calibrated and combiner A's held-out gain transferred to test in full.
- Leaderboard top: **0.9903**. Gap: **+0.0011**.
- **Recommended #2 (built, validator PASS): `~/amlc_ws/heur/subs/matching_results_SUB2b_Au1add_FRfrA.tsv`**, md5
  `975084b25fe28b35f8e31d4fd374de2f` = #1 + ADD on US/IN (+7,615 pairs, labelled +0.00035 LB) + France combiner FR-A with the
  France rules. *Estimate* ≈ 0.9899 [0.9896, 0.9902].
- Only f6plus is still working (FR-A2, for #3). Only the user submits; as of 20:10 the user has #2 and #3 left tonight.

## 1. The competition
- Entity resolution: link each S1 company (clean) to its S2/S3 vendor records. Output per S1: comma-separated matched ids.
- Metric: macro F0.5 per S1. **LB = 0.3827·US + 0.4675·IN + 0.1498·FR.** France has **no labels** in train (unseen country).
- Generator invariants (train): 3.46 true pairs per S1; 5.58% empty S1; **max 5 S2 / 6 S3 per S1**; each vendor has at most one S1.
  Decoys: house number shifted by +{1,2,3,4,5,7,9,11,13,21} on the same street, often with a prepended decoy word. Test has ~2x
  the shifted near-duplicates of train.
- Final zip must include `output/candidate_pairs.tsv` (organiser size rule) and a methodology doc. Deadline 27 Sep 23:59 IST.
- Scores measured on the LB: F6 (teammate) 0.98725; ours with F6 US/IN + our old France F3 0.98683 (→ F6's France is +0.0028
  France-F0.5 better than F3); **#1 0.98922**.

## 2. Architecture of #1 (diagram: https://claude.ai/artifact/BMfur7FWXNyRYLzZ5e9sPe, private to the user)
**US/India** = F6's pipeline + our layer on F6's uncertain vendors:
1. F6: fine-tuned multilingual-e5-small retrieval (top-20 per vendor, 99.5% recall) → listwise cross-encoders with a "no match"
   option (bge-reranker-v2-m3 568M; e5-base name specialist; e5-base address specialist; e5-small v1 CE) + ~50 string/number
   features → LightGBM (255 leaves) → vendor rule: best S1 if p ≥ 0.50 and p − p₂ ≥ 0.30; caps 5 S2 / 6 S3 per S1.
2. **Combiner A** (ours): zone = vendors whose bge top-1 no-match prob is in [0.001, 0.999) or with a small bge margin
   (598,486 test records). Qwen3.5-4B + LoRA judge `Arushhh/xw-q35-pr` scores the top-3 bge candidates (1,072,328 pairs).
   LightGBM with 18 features (F6 p/rank/gap/p2/ncand/src, Qwen logit/rank/gap/pnull, bge ce2 + rank/gap/pnull, e5 name ce3 + pnull,
   e5 addr ce4 + pnull), cross-fitted on F6's labelled HOLD (two halves, averaged). Zone rule p ≥ 0.65, margin ≥ 0.40.
   HOLD REPORT 0.99029 → 0.99176 (+0.00147); no-Qwen control +0.00029; US-only → India +0.00114.
3. **U1 set-context prior ×0.5** (label-free, zone only): nudges a pair by how its S1's confident matches split between S2 and
   S3 vs the generator's split. On top of A: HOLD +0.00010 / +0.00016.
**France** = F6's France picks (canonicalise French noise → e5-small → core-name bge reranker that drops SARL/EURL/SASU,
country and filler words → LightGBM, accept p ≥ 0.60; 855,255 pairs) + label-free rules: R1 −21, R4 +1,168, Key A +2,130,
FILL +8,627, DEV +4,360, then one parent per vendor + caps → 871,519 pairs.

## 3. What was measured (real labels unless noted) — full table in `~/amlc_ws/LEDGER.md`
| Change | Evidence | ΔLB (est.) | Status |
|---|---|---|---|
| Combiner A (US/IN) | F6 HOLD +0.00147 (US 0.98998→0.99138, IN 0.99055→0.99202) | +0.0012 | in #1, LB-confirmed |
| U1 prior on A | HOLD +0.00010/+0.00016 | +0.0001 | in #1 |
| France rules R1/R4/KeyA/FILL/DEV on F6 France | India rehearsal + US/IN analogs (R4 90.8% true, Key A 98.6%, FILL pattern 96–98.5%) | +0.0006 | in #1 |
| France combiner FR-A (F6 France p + bg_core + Qwen3.5) | stand-in on US/IN HOLD: 0.98580 → 0.98938 (+0.00358); no-Qwen +0.00073; transfer US→IN +0.00373 (85%), IN→US +0.00157 (64%) | +0.0002 to +0.0006 | in #2 (probe) |
| ADD (our CE p ≥ 0.98, vendor unassigned) on F6 | US +0.0002, IN +0.0007 | +0.0004 | superseded by A; on A with old CE only +0.00016/+0.00032 |
| **ADD with our level-2 (LALLFR) p ≥ 0.98 on top of A** (vendor unassigned by A, S1 non-empty) | usin_combo, 30,106 labelled S1: US +0.00048, IN +0.00046 | **+0.0004** | for #3; test add list from usin_combo |
| France v3 features (our France route) | India rehearsal 0.96773 → 0.96859; France-route CV 0.98913 → 0.98925 | vs F6-based France unknown | used as FR-A2 features |
| R1b (decoy-only word added at any address, remove) | India selected hits 0% true, +0.00017 | ~0 | in #2 via make_fr_on_base.py |
| FAILED (do not retry) | R2 (identical name + shift, −0.00094), R3 (same-address category swap, selected pairs 98.7–100% true), R4 on F6 US/IN (−0.0002), our S1 decoder on F6 p (−0.0004/−0.0007), anchored LoRA judge, canonical-view judge (stopped), domain/address keys, uniform logit shift | — | dropped |

## 4. Submission files (all official-validator PASS with `--check-ids`), `~/amlc_ws/heur/subs/`
| File | md5 | Contents | LB / estimate |
|---|---|---|---|
| matching_results_SUB1_Au1_FRf6repro.tsv | 6fec4715eeb05bc4332e345d3f210d00 | #1: US/IN A+U1; France F6 + rules | **LB 0.98922** |
| **matching_results_SUB2b_Au1add_FRfrA.tsv** | 975084b25fe28b35f8e31d4fd374de2f | **recommended #2**: US/IN A+U1+ADD; France FR-A + rules | ≈ 0.9899 [0.9896, 0.9902] |
| matching_results_SUB3alt_Au1add_FRf6repro.tsv | e30483b3ed8e9debe310145e2a4d3c86 | #3 fallback if FR-A hurts: US/IN A+U1+ADD; France = #1's | ≈ 0.98957 |
| matching_results_SUB2_Au1_FRfrA.tsv | ff37341f1ca7fda53f8304362dbb3fde | #2 candidate: US/IN as #1; France = FR-A + rules (+9,957/−7,763 France pairs vs #1) | ≈ 0.9895 [0.9891, 0.9898] |
| matching_results_SUB2probe_Au1_FRv3.tsv | 8e73dc4177c9f26a6b4a6af552923597 | US/IN as #1; France = our v3 + R1/R4/KeyA | 0.9892 ± 0.0006 (label-free: ~350 likely decoys at +1/+2) |
| matching_results_NOW_F6u1add_FRrepro.tsv | 0a385b39febcf1b81136bf9bd9c84126 | US/IN F6+U1+ADD(old CE) | ≈ 0.9886 (fallback only) |

Label-free France check of #2 vs #1: mirror meter (+k minus −k selected) −535 vs −721, +k pairs with a decoy word 5 vs 4, per +1/+2
{199,162} vs −1/−2 {192,206} → no shifted-decoy excess.

## 5. In flight at handoff
- **f6plus → FR-A2** = France combiner + our France v3 p as extra features (train: `~/amlc_ws/agents/r2/fr_features/runs/fr_all/oof.parquet`,
  test: `.../fr_all/fr_pred/pair_probs.parquet`). Ships only if BOTH transfer gains beat FR-A's (US→IN +0.00373, IN→US +0.00157).
  Output `~/amlc_ws/agents/r2/f6plus/out/fr_A2_decisions.parquet` + `out/DELIVERED_FR_A2.md`. ETA ~21:00–21:30 (not measured).
  This agent lives in the OLD Claude session; keep that terminal open until the DELIVERED file appears. Code: `f6plus/scripts/`
  (hold_fr_combiner.py, fr_apply.py, fr_predict_f6.py).
- Delivered and done: learners (`learners/runs/usin_l2_test_p.parquet`, DELIVERED.md), usin_combo
  (`usin_combo/out/usin_add_l2_on_A.parquet`, md5 90bb52b8…, 7,615 adds at LALLFR p ≥ 0.995; TUNE +0.00045/+0.00031,
  REPORT +0.00043/+0.00040 US/IN; worst case still +0.0004/+0.0002). A+U1+ADD decisions: `~/amlc_ws/agents/r2/postproc/sel/usin_A_u1_add.parquet`.

## 6. How to build and verify (CPU env `~/amlc_cpu`, always `POLARS_MAX_THREADS=16`)
```bash
cd ~/amlc_ws/heur
# France rules on any France base selection (parquet s1_id,cand_id) -> France rows. Self-check: on F6's France it reproduces #1's additions exactly.
~/amlc_cpu/bin/python make_fr_on_base.py NAME BASE_SEL.parquet subs/fronly_NAME.tsv
# Assemble US/IN decisions (parquet or tsv) + France rows; asserts 1,732,544 S1, no vendor twice, <=11 per S1, 5 S2 / 6 S3 caps
~/amlc_cpu/bin/python build_full.py subs/matching_results_NAME.tsv US_IN.parquet subs/fronly_NAME.tsv
cd ~/amlc_ws && ~/amlc_cpu/bin/python raw/utils/validate_submission.py --matching heur/subs/matching_results_NAME.tsv --test-dir raw/dataset/test --check-ids
md5sum heur/subs/matching_results_NAME.tsv
```
- US/IN with ADD: concat `~/amlc_ws/agents/r2/postproc/sel/usin_A_u1.parquet` with usin_combo's add list (already filtered to
  vendors unassigned in A+U1 and non-empty S1), then build_full (it re-checks caps and duplicates).
- Label-free France dashboard: `cd ~/amlc_ws/agents/r2/fr_features && ~/amlc_cpu/bin/python code/dash.py --desc work/desc_fr_test.parquet --roles work/roles_fr_test.parquet A=pairs.parquet B=...`
  (pairs parquet needs s1_id, cand_id, raw, cal, selected). Mirror excess > 0 at +1/+2 means accepted shifted decoys.
- US/IN label-free audit: `~/amlc_cpu/bin/python ~/amlc_ws/agents/r2/planner/work/usin_audit.py FILE.tsv`.
- Final zip candidate file: `cd ~/amlc_ws/agents/r2/recall && POLARS_MAX_THREADS=8 ~/amlc_cpu/bin/python build_candidate_pairs.py --matching <FINAL.tsv> --out <zip>/output/candidate_pairs.tsv --tau 1e-4 --stats <zip>/output/candidate_stats.json`
  (exits 1 if a matched pair is outside the candidates; ADD pairs may be outside F6 survivors — then add our stage-1 survivors).
- Optional untested lever: U1 on France-A's zone p — `~/amlc_ws/agents/r2/postproc/fr_f6_u1.py <p.parquet> [base_sel]` with
  `~/amlc_ws/agents/r2/f6plus/out/fr_FR_zone_p.parquet`.

## 7. Recommended plan for the last two submissions
1. **#2 = SUB2b_Au1add_FRfrA.tsv** (all positive-expected changes). Expected LB2 ≈ 0.98957 + France-A effect.
   France-A effect on LB = LB2 − 0.98957 (ADD's +0.00035 is label-backed, so attribute the residual to France).
2. **#3** (France-only change vs #2, so its difference measures France exactly):
   - If LB2 ≥ 0.98957 (FR-A helped or was neutral): if FR-A2 shipped (DELIVERED_FR_A2.md says pass), build
     `make_fr_on_base.py frA2 ~/amlc_ws/agents/r2/f6plus/out/fr_A2_decisions.parquet subs/fronly_frA2_rules.tsv`, then
     `build_full.py subs/matching_results_SUB3_Au1add_FRfrA2.tsv ~/amlc_ws/agents/r2/postproc/sel/usin_A_u1_add.parquet subs/fronly_frA2_rules.tsv`,
     validate, md5. If FR-A2 did not ship, consider U1 on FR-A's zone p (postproc/fr_f6_u1.py) or keep #2 as final.
   - If LB2 < 0.98957 (FR-A hurt): **#3 = SUB3alt_Au1add_FRf6repro.tsv** (already built and validated).
   - Passing 0.9903 needs the top of every range; be honest with the user about that.

## 8. Machine and account rules (also in ~/workspace/CLAUDE.md)
- Shared GPU box (2x RTX PRO 6000, sm_120): run `nvidia-smi` first; never kill/suspend other users' processes; pin with
  `CUDA_VISIBLE_DEVICES`; GPU locks in `~/amlc_ws/gpu_locks/`. Disk ~94% full: `df -h /` before downloads. No sudo.
- **Long jobs only in tmux** — never as Claude background tasks (a SIGSTOP killed France v2 once).
- Envs: GPU `~/amlc_venv` (Python 3.12, torch 2.9.1+cu128, transformers 5.17, peft 0.21, fla 0.5.2); CPU `~/amlc_cpu`
  (lightgbm 4.7.0, polars 1.44.2, pandas 3.0.6). System Python 3.14 breaks torch.compile/fla.
- Tokens (HF + GitHub) in `~/workspace/workml/.env`: load silently, never print. HF repos stay private; never change visibility,
  never delete Hub files, never launch HF Jobs. **Never copy the team's scored-submission files (F6 etc.) to any other service.**
- Local data cap 150 GB (blocks, raw, norm local; no embeddings). AWS box `ssh amlc-box` rules: docs/inbox/003 §C.

## 9. Lessons
- Judge a rule on the pairs a model actually SELECTS, not on cell averages (R2 and R3 failed that way).
- France has no labels: use US/IN stand-ins with cross-country transfer tests, label-free meters, or France-only LB probes
  (hold US/IN fixed). LB noise ≈ 0.00002.
- Our France decoder violated the 5 S2 / 6 S3 caps on 40 S1; build_full.py now asserts caps.
- Estimates have been calibrated (#1: est 0.98915, LB 0.98922). Report every result as labelled F0.5 before → after plus the
  total estimated LB.

## 10. File index
- Ledger `~/amlc_ws/LEDGER.md`; briefings `~/amlc_ws/agents/BRIEFING.md`, `BRIEFING_R2.md`.
- Agent folders `~/amlc_ws/agents/r2/{f6plus,postproc,planner,recall,fr_features,learners,usin_combo,finetune}` (REPORT.md,
  scripts, out/). Postproc's final report was not written to disk; its content is summarised in §3 and LEDGER.md.
- F6 weights `~/amlc_ws/f6/models/`; F6 code and doc `~/amlc_ws/amlc-scored/v2_F6_0.98725/f6code/team_submission/`.
- Data: `~/amlc_ws/raw/dataset/{train,test}`; normalized blocks `~/amlc_ws/blocks/norm/`.
- Submission builders `~/amlc_ws/heur/` (make_fr_on_base.py, build_full.py, build_variant.py, fr_heur.py).
- Git: `~/workspace/workml/AMLC-2026-Arush` (GitHub Arush777/AMLC-2026-Arush, private); tonight's code and docs are pushed on
  branch `handoff-26sep` under `tonight_26sep/`.
