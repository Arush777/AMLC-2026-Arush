# usin_combo — DELIVERED (26 Sep 2026, 20:05 IST)

**Verdict: SHIP.** ADD our level-2 stack's confident pairs on top of combiner A (+U1). The rule passes the pre-registered gate
on the held-out half (≥ +0.0003 US/IN F0.5 in both countries). Expected effect ≈ +0.00035 LB.

## The add list
- File: `/home/arush/amlc_ws/agents/r2/usin_combo/out/usin_add_l2_on_A.parquet` with columns (s1_id, cand_id).
  7,615 pairs (US 3,472 / India 4,143). md5 90bb52b8204558a82add1e2d8c37917c.
- Apply it as a pure union with `~/amlc_ws/agents/r2/postproc/sel/usin_A_u1.parquet`. No pair of A+U1 is removed.
- How the list was built:
  - p = learners' LALLFR level-2 test probability (`learners/runs/usin_l2_test_p.parquet`, column p).
  - Threshold: p ≥ 0.995.
  - Base filters: the vendor is unassigned in A+U1, and the S1 is non-empty in A+U1.
  - US/IN only. Each vendor goes to one S1 (the one with the highest p).
  - Caps of 5 S2 / 6 S3 / 11 total per S1 still hold after the adds (6 pairs were capped out).
- Checks: no vendor appears twice, and no vendor overlaps A+U1.
  - The test add rate matches the labelled expectation: 52.4 (US) / 51.1 (IN) adds per 10k S1 on test vs 58.7 / 54.8 on the
    labelled overlap.
  - So the test p shows no calibration inflation at this threshold.
- Alternatives in the same folder: `usin_add_l2_on_AU1_t0.99.parquet` (9,026 adds) and `_t0.98` (10,686).

## Measurement (F6's own P2 protocol)
Setup:
- Estimator: f6plus's faithful port of F6's evaluator — IDX universe, eb Poisson-Gamma estimator, and F6's TUNE/REPORT halves.
- Scored set: the labelled overlap O = F6 HOLD ∩ our 300k OOF, 30,106 S1 (US 18,067 / IN 12,039). Both systems are clean on it.
- Base: arm A exactly as deployed (`hold_A_final_Y`): non-zone vendors use F6 (0.5, 0.3), zone vendors use (0.65, 0.4), caps 5/6.
- Second opinion: the L2 LALLFR OOF.

| threshold | TUNE ΔUS / ΔIN | REPORT ΔUS / ΔIN |
|---|---|---|
| 0.98 | +0.00024 / +0.00043 | +0.00064 / +0.00049 |
| **0.995 (chosen on the TUNE half only)** | +0.00045 / +0.00031 | **+0.00043 / +0.00040** |

- Reverse check: choosing on REPORT gives t 0.90, and TUNE then scores US +0.00019 / IN +0.00051. That also passes, via the
  one-country clause.
- An independent estimator (the full-O "vis-spread" estimator from REPORT.md) agrees: +0.0004 to +0.0005 in both countries
  for t in 0.95–0.995.
- Worst-case bound: count every add of a vendor outside the HOLD window as a false positive. The gain is still positive in both
  countries (US +0.0004 / IN +0.0002 at t 0.98).

## Caveats
- The gain was measured on top of A, not A+U1. U1 changes 3,000 added / 2,502 removed pairs out of 4.99M, so the interaction
  should be small. The adds are built on A+U1's own assignments.
- The learners' test path for L2 could not be checked on labels, because held-out train S1 have no CE scores. It is supported
  only by the sanity counts and by the matching add rates above.
- Not shipping any of these (all measured, all fail the gate):
  - the CE-model ADD on top of A (+0.00016 / +0.00032);
  - DROP rules of any model;
  - a 2nd-tier ADD with A unsure;
  - the source-split prior;
  - SWAP.
- Full evidence: `REPORT.md` (R0–R7).
