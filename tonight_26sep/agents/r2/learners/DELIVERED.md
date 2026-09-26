# learners (round 2) — delivered files, 26 Sep 2026 20:02 IST

## 1. US/IN level-2 TEST probabilities (for usin_combo's ADD rule on top of combiner A)
- **File:** `~/amlc_ws/agents/r2/learners/runs/usin_l2_test_p.parquet`
  - 4,939,236 rows, i.e. every US/IN test pair with L2 p ≥ 0.90.
  - 1,385,884 S1.
  - p ≥ 0.98: 4,890,580 pairs (US 2,181,820, IN 2,708,760).
  - No nulls; (s1_id, cand_id) is unique.
- **Columns:**

  | column | meaning |
  |---|---|
  | `s1_id` | S1 id |
  | `cand_id` | S2-/S3- vendor id |
  | `p` | level-2 LALLFR calibrated probability (the value to use) |
  | `l1_cal` | level-1 dg_ft_ce calibrated probability |
  | `l1_raw` | level-1 raw score |
  | `noce_raw` | vendor-side scorer: no-CE level 1, mean of 5 folds |
  | `country` | us / india |
  | `sel_l2`, `sel_l1` | expected-F0.5 decode + one-parent over all US/IN test pairs |

- **Full table:** box `/data/amlc/exp26/gpuw/r2_learners/usin_test/usin_l2_test_all.parquet` (54,603,698 US/IN test pairs, same columns). Also on the box: `sanity.json`, `full.log`, and the script `usin_test_l2.py`, whose local copy is `~/amlc_ws/agents/r2/learners/usin_test_l2.py`.
- **Model:** the HF lane's US/IN level-2 stack from box `/data/amlc/exp26/stack/runs/stackE_ship/out/ship`, variant LALLFR. Its feature groups:
  - S1 side;
  - source;
  - empty-address flags;
  - coherence;
  - density-robust vendor side over ALL test S1 (best-other / margin / own);
  - the top-20 level-1 features.

  It sits on top of level 1 `models/dg_ft_ce` (fine-tuned e5 + bge CE fusion).
- **Labelled evidence:**
  - CV on 300k train S1 (harness, exact decoder + one-parent): L1 0.98859 → LALLF 0.99035 / LALLFR 0.99034.
  - usin_combo's ADD rule on top of combiner A (L2 p ≥ 0.98, vendor unassigned by A, S1 non-empty in A): US +0.00048, IN +0.00046, measured on the 30,106-S1 labelled overlap.
- **Labelled check of the TEST code path: NOT obtained.** I ran the test pipeline on 30k held-out train S1, but those S1 have no bge-CE scores. The CE is only scored for universe S1, so level 1 ≈ 0 there and the check gave F0.5 0.085 for both L1 and L2. It is invalid as a check.
  - Validation of the test file therefore rests on the OOF evidence above plus these test sanity counts (all 54.6M US/IN pairs):

    | selection | pairs | per S1 | empty S1 |
    |---|---|---|---|
    | L1 | 4,931,177 | 3.3475 | 5.77% |
    | L2 | 4,972,069 | 3.3753 | 5.79% |

  - L2 adds 49,218 pairs and drops 8,326. The net +0.83% is about twice the +0.43% seen in OOF, so the conservative ADD filter (p ≥ 0.98, vendor unassigned, S1 non-empty) matters.
  - A 20k-S1 smoke test ran end to end on the same code.

- **Update 20:10 IST, from usin_combo:** the file is used.
  - Rule: ADD on top of A+U1 at p ≥ 0.995. The threshold was chosen on F6's TUNE half.
  - On the REPORT half: ΔUS +0.00043, ΔIN +0.00040, under F6's P2 protocol.
  - Adds on test: 7,615 (US 3,472, IN 4,143).
  - Test add rates are 52.4 (US) and 51.1 (IN) per 10k S1, against 58.7 and 54.8 expected from OOF. So there is no sign of probability inflation at the top end, which partly offsets the missing labelled check above.
  - Their output: `agents/r2/usin_combo/out/usin_add_l2_on_A.parquet`. Their summary: `agents/r2/usin_combo/DELIVERED.md`.

## 2. France-route level-2 stack (not used tonight; France base is F6)
- **File:** `~/amlc_ws/agents/r2/learners/runs/frstack/france_pair_probs_l2.parquet`
  - 9,464,548 France pairs.
  - Columns: `s1_id`, `cand_id`, `raw_l1`, `cal_l1`, `sel_L1`, plus `cal_<V>` / `sel_<V>` for V in L0, LA, LADE, LADEC, LADEBU, LADECBU and their `_hedge` versions (0.8·logit L2 + 0.2·logit v2_nollm).
  - Level 1 = fv2 v2 with the unstripped Qwen3.5 France scores.
- **Evidence:**
  - India rehearsal (train US only): LADEC 0.97424 vs 0.97117 (+0.00308, CI [+0.00285, +0.00332]).
    - Mean precision 0.99201.
    - US OOF 0.98699 (+0.00045).
    - LADEC + hedge 0.97483 vs 0.97210.
  - France-route US/IN CV: 0.98961 vs 0.98913 (+0.00047).
  - On France: LADEC 837,602 pairs vs L1 839,760 (net removal; a label-free warning).

## 3. Other measured components (India rehearsal, level 1 = noise-strip A)
Measured against my paired re-train of level 1 (0.97172; retrain noise about ±0.0005):
- LightGBM interaction constraints [LLM | rest]: −0.0003.
- Monotone constraint on sim_ce: +0.0001.
- feature_fraction 0.5: +0.0000, and it removes the hedge gain.

Not run: XGBoost / CatBoost.

Logs: `~/amlc_ws/agents/r2/learners/logs/RESULTS.tsv`.
