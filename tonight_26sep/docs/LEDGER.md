# AMLC ledger — every change, its measured effect and its extrapolated LB effect (updated as results land)

**Submission #1 (A+U1 US/IN, F6+rules France) scored 0.98922 on the LB (est 0.98915): the extrapolation is calibrated and combiner A transferred fully.**

LB = 0.3827·US + 0.4675·IN + 0.1498·FR. US/IN rows = F6's in every file unless stated. Anchors (measured on the LB):
F6 = 0.98725; ours 0.98683 (= F6 US/IN + our F3 France) → F6 France − F3 France = +0.0028 exactly.
France extrapolation: ΔLB = 0.1498 × ΔFrance, with ΔFrance ≈ 0.5–1.0 × the India-rehearsal gain (unseen-country analog) or a
per-pair valuation with label-checked truth rates. US/IN: ΔLB = 0.3827·ΔUS + 0.4675·ΔIN, measured directly on labels.

| # | Change | Lane | Labelled macro F0.5 (before → after) | Measured where | Est. ΔFrance / ΔUS·IN | **Est. ΔLB** | Confidence | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | Qwen3.5 judge replaces Qwen3-4B (France v2) | T1 | 0.9601 → 0.96755 (+0.0074) | India rehearsal | FR 0 to +0.005 | 0 to +0.0007 | medium | in our files |
| 2 | Noise-word strip before the judge | gate | 0.96769 → 0.97117 (+0.0035) | India rehearsal | FR ≈ 0 (only 26.7k France pairs change) | ≈ 0 | high (small in FR) | measured |
| 3 | Hedge blend 0.8 LLM / 0.2 no-LLM | ensemble | 0.97117 → 0.97210 (+0.0009 on top of #2; +0.0029 alone) | India rehearsal | FR +0.001 to +0.003 | +0.00015 to +0.00045 | medium-high | in v3blend files |
| 4 | R1 drop decoy-word + shifted-number pairs | rules | cell 0% true in US/IN labels; India sel. 1 pair | US/IN train | FR +0.0011 (ours) / +0.00001 (F6) | +0.00016 / ≈0 | high | in files |
| 5 | R2 drop identical-name + shifted-number | rules | 0.96755 → 0.96662 (−0.00094), selected pairs 93.8% true | India rehearsal | — | — | FAILED | dropped |
| 6 | R3 drop same-address category swaps | rules | SELECTED pairs are true: India rehearsal 98.7% (−0.0022), US OOF 100% (−0.0037), F6 HOLD IN 99.6% / US 100% (−0.0022/−0.0036) | India rehearsal, US OOF, F6 HOLD | FR ≈ −0.004 | ≈ −0.0006 | FAILED | withdrawn |
| 7 | R4 add no-address vendor with unique name core | rules | 0.96755 → 0.96817 (+0.00062; 1,330 adds 90.8% true) | India rehearsal | FR +0.0004 (F6) / +0.0018 (ours) | +0.00006 / +0.00027 | high | in files |
| 8 | F6 second opinion (F6 pairs with our p ≥ 0.3) | ensemble | analog +0.0017 (added pairs 81% true) | India rehearsal (no-LLM as 2nd system) | FR +0.001 to +0.002 | +0.00015 to +0.0003 | medium | v3blend_f6op |
| 9 | Anchored LoRA continuation of the judge | finetune r1 | India AUC .98908 → .98672 | India val | — | — | FAILED | dropped |
| 10 | Our S1 decoder on F6's US/IN probabilities | postproc | US −0.00044, IN −0.00071 | F6 labelled HOLD | — | — | FAILED | dropped |
| 11 | Vendor veto (best p ≥ 0.7, margin ≥ 0.3) on our decoder | postproc | +0.00023 (train density) / +0.00094 (test-like decoys) | India rehearsal | FR +0.0005 to +0.001 | +0.0001 | medium-high | in v3u files |
| 12 | Source-split prior ×0.5 (+ veto) | postproc | +0.00047 / +0.00175 (test-like); with R4 +0.00106 total; on the f6op base +0.00044 / +0.00097 | India rehearsal | FR +0.0004 to +0.0018 | +0.00006 to +0.00027 | medium-high | in v3u files |
| 13 | Key A: invented-brand rename at a unique exact address | recall | precision US 0.990 / IN 0.925 (train, outside candidates); India rehearsal 0.96755 → 0.96780 (+0.00025; 365 adds, 98.6% true) PASS | US/IN train + India rehearsal | FR +0.0005 (F6) / +0.0025 (ours) | +0.0001 / +0.0004 | high | pending France pair file |
| 13b | Key BL: no-address vendor, name shared by 2–5 S1, unique legal-form match | recall | India +0.00006 (86 adds, 87% true) PASS (tiny) | India rehearsal | ≈0 | ≈0 | high | optional |
| 13c | Domain-form key / address+identical-core key | recall | 35% / 22% true → −0.0003 / −0.0002 | India rehearsal | — | — | FAILED | dropped |
| 19 | France FILL: v2-only same-address pairs whose added words are only noise words (fils, cie, associés, &, services, et); vendor unused by F6 | planner | pattern test P(true) ≈ 0.95 (break-even 0.72) | France label-free recipe + US/IN analog | FR +0.0026 (0.0009 at P=0.8) | +0.0004 | medium-high | in *_fill files |
| 14 | US/IN: re-decide F6's uncertain slice with Qwen3.5 (combiner A) | f6plus | F6 HOLD REPORT 0.99029 → **0.99174 (+0.00144)**; US 0.98998→0.99138, IN 0.99055→0.99202; control w/o Qwen +0.00029 | F6 HOLD, F6 P2 protocol, cross-fitted | US +0.0014, IN +0.0015 | **+0.0012** | high (measured, control arm) | test scoring on GPU1, ETA ~19:30–20:30 |
| 14b | US/IN: set-context (S2,S3) prior ×0.5 | postproc | on F6: US +0.00034/+0.00039, IN +0.00010/+0.00018; **on top of combiner A: +0.00012 (both halves, both countries)** | F6 HOLD, F6 protocol | US/IN +0.00012 | +0.0001 | medium-high | applied to combiner test p when delivered |
| 14c | US/IN: ADD our CE model's pairs with p ≥ 0.98 where F6 left the vendor unassigned | usin_combo | on labelled overlap O (30k S1): US +0.00023, IN +0.00086 (se .00036); cross-fitted US +0.0002, IN +0.0008; FP-corrected US +0.0002, IN +0.0007 | F6 HOLD ∩ our OOF | US +0.0002, IN +0.0007 | +0.0004 (not additive with #14) | medium-high | being re-measured on top of #14 |
| 15 | US/IN: R4 on F6 (no-address unique-name vendors F6 rejected) | postproc | US −0.00019 (75 adds, 72% true), IN −0.00015/−0.00022 (41 adds, 73%) | F6 HOLD, F6 protocol | — | — | FAILED | dropped |
| 16 | France v3 features (signed +k/−k shift, label-free added-word role, raw counts) | fr_features | India rehearsal 0.96773 → 0.96859 (+0.00086); France-route CV 0.98913 → 0.98925; France mirror excess 868 → −138 | India rehearsal + CV + France label-free | vs F6-based France: unknown (14.4k F6-only / 22.3k v3-only pairs); label-free: v3 +350 likely decoys at +1/+2, +250 likely true at k≥3 | probe: ΔLB = 0.1498·ΔFR | medium | PASSED gates; France probe file ready (v3 + R1 + R4 + KeyA, per-source cap: 40 S1 over cap in raw v3 fixed) |
| 17 | Level-2 stacking / XGBoost | learners | ? | India rehearsal | ? | ? | pending | running |
| 18 | Judge trained on canonical-view inputs (LoRA Qwen3.5) | finetune | pair AUC India H1: canonical 0.9860 vs raw 0.9891 vs noise-strip 0.9930; mean(canonical, strip) 0.99358 (+0.0006) — gate (fusion F0.5) pending | India rehearsal | likely ≤ 0 | likely 0 | low | running (resumed 19:20), gate pending |
| 20 | France-route level-2 stacking | learners | India rehearsal +0.0005–0.0007 (below +0.001 bar); France-route CV 0.98913 → 0.98961 | India rehearsal + CV | small | ≤ +0.0001 (our France base only) | medium | not for the F6-based France |
| 21 | US/IN level-2 of our model as second opinion on top of combiner A | learners + usin_combo | our US/IN CV 0.98859 → 0.99036 (+0.00176); ADD-on-A with the old CE model +0.00016/+0.00032 (below gate) | our CV / labelled overlap O | ? | ? | pending | measuring |
| 22 | Candidate cascade for F6 US/IN (organiser size rule) | recall | F6 HOLD: 0 decision changes, F0.5 identical; 100% of F6 test picks kept; 14.1 → 4.5 cands/S1 | F6 HOLD | 0 | 0 (ranking criterion only) | high | for the final zip |

## Total estimated LB (US/IN = F6 unless stated; central [range])
| File (~/amlc_ws/heur/subs/) | MD5 | France recipe | US/IN | Est. total LB |
|---|---|---|---|---|
| F6 (measured) | — | F6 | F6 | 0.98725 |
| matching_results_F6_R14.tsv | d18fba4827ba91e433b649659ef44657 | F6 + R1 + R4 | F6 | 0.98731 [0.9872, 0.9874] |
| matching_results_F6_R14_KA_fill.tsv | 7308f6c7feddc5d966ff691e7bc66f12 | F6 + R1 + R4 + KeyA + fill | F6 | **0.9878** [0.9875, 0.9879] |
| ~~matching_results_F6_R134_KA_fill.tsv~~ | c9cafd097109d52714780ba90c9b6ace | withdrawn (R3 failed) | F6 | — |
| **F6_R14_KA_fill + US/IN combiner A (#14) + prior (#14b)** | pending (~20:30) | F6 + R1 + R4 + KeyA + fill | F6 + combiner A + U1 | **≈ 0.9891** [0.9886, 0.9894] |
| + ADD (#14c) if its marginal on top of A stays positive | pending | as above | + ADD | ≈ 0.9893 |
| **SUB1_Au1_FRf6repro.tsv** (19:31, 6fec4715eeb05bc4332e345d3f210d00) = submission #1 · **LB MEASURED 0.98922** (est 0.98915) | — | F6 + R1 + R4 + KeyA + fill + dev (repro) | combiner A (HOLD +0.00147; US-only→IN +0.00114) + U1 (+0.00010/+0.00016) | **≈ 0.9892** [0.9886, 0.9894] |
| SUB2probe_Au1_FRv3.tsv (19:31, 8e73dc4177c9f26a6b4a6af552923597) = France probe | — | France v3 + R1 + R4 + KeyA (cap-fixed) | as #1 | 0.9892 ± 0.0006 (LB2 − LB1 = 0.1498·ΔFR) |

## Submission-ready files (validator PASS)
| File (~/amlc_ws/heur/subs/) | MD5 | Contents | Est. LB |
|---|---|---|---|
| matching_results_F6_R134.tsv | fbdcb5a36451fa2e8d6a8d0e79c36ccf | F6 + #4 + #6 + #7 | ≈ 0.9877 (0.9870–0.9880) |
| matching_results_F6_R13s4.tsv | 1bd6c44f4129c505341112b0f860297a | F6 + #4 + #6 (only where our model and judge also reject) + #7 | ≈ 0.9875 (0.9871–0.9876) |
| matching_results_F6_R14.tsv | d18fba4827ba91e433b649659ef44657 | F6 + #4 + #7 | ≈ 0.98731 |
| matching_results_v3blend_f6op_R14.tsv | 59702158db2816301d48992d261d98d8 | ours: #1 + #3 + #8 + #4 + #7 | 0.9868–0.9880 (planner: likely below F6) |
