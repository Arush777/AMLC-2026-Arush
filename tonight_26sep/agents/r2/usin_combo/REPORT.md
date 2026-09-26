# usin_combo — F6 US/IN rows + our US/IN model as a second opinion (round 2)

Status: DONE (20:05 IST). Shipped: `out/usin_add_l2_on_A.parquet` = 7,615 adds (US 3,472 / IN 4,143) on top of A+U1
(L2 LALLFR p ≥ 0.995, chosen on F6's TUNE half; REPORT half ΔUS +0.00043 / ΔIN +0.00040). See DELIVERED.md.
Log of every result (with timestamps) below the summary.

Gates (pre-registered, real labels only): a US/IN change ships only if it gains >= +0.0003 US/IN F0.5 on labels in BOTH
countries, or >= +0.0005 in one without loss in the other.

## Bottom line
1. **Labelled overlap built exactly.** F6's HOLD set was reverse-engineered to entity ids (100% verified), giving
   O = F6 HOLD ∩ our 300k OOF = 30,106 labelled S1 on which both systems are clean and directly comparable.
2. **F6 is the stronger US/IN system** (on O, ours − F6: CE model −0.0024 / −0.0023; LLM model −0.0017 / −0.0015; level-2
   stack −0.0008 / −0.0008). It finds ~700 more true pairs per 30k S1 at equal false positives. So "our model as a second
   opinion" can only help where F6 is silent: **ADD our confident pairs whose vendor F6 left unassigned.** Dropping F6's
   pairs that our model rejects never works (too few, and ~50–95% of them are true).
3. **Verdicts (Δ US / Δ India on O, test-exposure weighting):**
   | rule | on top of | ΔUS | ΔIN | gate |
   |---|---|---|---|---|
   | ADD ours-CE p ≥ 0.98, vendor unassigned, S1 non-empty | F6 | +0.00023 | +0.00100 | **PASS** (IN ≥ .0005, US ≥ 0) |
   | same | f6plus arm A | +0.00016 | +0.00032 | FAIL (below gate; optional) |
   | **ADD level-2 stack (LALLFR) p ≥ 0.98, vendor unassigned, S1 non-empty** | **arm A** | **+0.00048** | **+0.00046** | **PASS** (both ≥ .0003; both halves) — shipped at p ≥ 0.995 (chosen on F6's TUNE half; REPORT +0.00043 / +0.00040 under F6's P2 eb protocol) |
   | same | F6 | +0.00055 | +0.00111 | PASS |
   | ADD ours-LLM (Qwen3-4B feature) p ≥ 0.98 | A / F6 | +0.00023/+0.00035 · +0.00035/+0.00105 | | no test scores exist |
   | DROP F6/A pairs with our p ≤ t (any model, t 0.001–0.1) | F6 / A | ≈ 0 / cross-fit < 0 | | FAIL |
   | 2nd-tier ADD (L2 ≥ 0.8–0.9 with A unsure), source-split prior, SWAP, 1/k | A + ADD | ≤ +0.00006 | | FAIL |
   Totals vs F6 on O: A + ADD(L2) = US +0.00174 / IN +0.00156 (≈ +0.0014 LB); A alone +0.00126 / +0.00110.
4. **Adding to an S1 the base leaves EMPTY is where the risk is** (one singleton FP costs India 0.0003): every shipped ADD
   is restricted to S1 that the base already predicts non-empty.

## Method (short)
- F6's labelled HOLD predictions (`v_scores.parquet`, qi/di indices) mapped to entity ids by re-running F6's `split.py`
  (rng 42) and reproducing its pool order; verified on all 759,958 label-1 rows and all group labels (100%).
- F6 on O = its p with its rule (best S1, p ≥ 0.5, p − p2 ≥ 0.3, caps 5/6); arm A = f6plus's final hybrid exactly as
  deployed on test (`hold_A_final_Y.parquet`); ours = OOF p (CE model = the model with test predictions; LLM model; level-2
  stack LALLF/LALLFR) decoded with the team decoder + one-parent (reproduces each run's CV exactly).
- Estimator ("vis-spread"): F6's HOLD universe only contains HOLD records + half the orphans (D_v), so every system is scored
  through that same window: TPs exact, FP events on D_v x 3.774 (F6's weight → test orphan density) and on other-S1 HOLD
  records x (all S1 / HOLD S1), each event spread over S1 with the same (tp, n) profile. Validated against our model's true
  full-universe F on O (error 0.0002–0.0004; F6's linear estimator is 0.001 optimistic). A-based numbers use A's P2-IDX
  universe (S1 index shrunk to test size) and F6's P2 weights. Bootstrap se over S1; crc32 half-splits for stability.

## Disagreement anatomy
- Test (F6 submitted vs our CE model): both 4,929,218 pairs; F6-only 57,817 (US 24,031 / IN 33,786; 13,267 of them outside
  our candidate set); ours-only 28,758 (US 10,329 / IN 18,429).
- Labels (O, CE model): both 97,232 pairs (99.99% TP). F6-only 1,105 pairs, 96% TP (363 are pairs our model scores 0.5–0.7
  and our decoder refused, 98% TP; 328 lie outside our candidate set, 94% TP) → F6 is right on its extra pairs.
  Ours-only 511: our low-confidence extras are mostly decoys/other-S1 records; at p ≥ 0.98 with the vendor unassigned by F6,
  233 of 236 visible pairs are true. Why F6 missed them: F6 p < 0.5 on its own top S1 (168), F6's top candidate is another S1
  (47, 45 India), margin < 0.3 (9), S1 not in F6's candidate list (12).
- Level-2 stack as the second opinion finds ~2x more of the pairs arm A still misses (214 vs 106 TP per 30k S1 at p ≥ 0.98).

## Files
- `out/usin_add_ce_cal0.98.tsv`, `out/usin_decisions_F6_plus_ce0.98.tsv` (F6 + CE ADD, all S1; R2) and the preferred
  non-empty version `out/usin_add_F6_plus_CEadd098_nonempty.tsv` / `out/usin_decisions_F6_plus_CEadd098_nonempty.parquet`
  (14,374 adds: US 3,655 / IN 10,719).
- Pending inputs → `scripts/s18_build_combined.py <p_file> <p_col> 0.98 <tag> A` writes `out/usin_add_<tag>.tsv` and
  `out/usin_decisions_<tag>.parquet` (base A + adds; no vendor twice; caps 5/6 respected).
- Scripts: `scripts/s01_map_f6.py` (F6 HOLD → ids), `s02`/`s14` (decode OOFs), `s03` (overlap frame), `evalO2.py`/`onA.py`
  (estimators), `s06`–`s17` (rules), `s08` (test disagreement), `s18` (deployment).

## Log of measured results

### R0 (18:32) Exact map of F6's labelled HOLD set to entity ids — DONE
- Reproduced F6's `split.py` (rng 42) and `pool_q` order (= train S2 then S3 TSV order, filtered to non-ENC-matched +
  unmatched records). Verified against F6's `v_scores.parquet`: qi→group/src/country agree 100%, all 759,958 label-1 rows
  map to the reconstructed true S1 (100%), all at HOLD S1. HOLD = 220,682 S1 (US 132,363, India 88,319).
  Files: `work/f6_map_s1.parquet` (di → S1 id, split), `work/f6_map_pool.parquet` (qi → vendor id, grp).

### R1 (18:37) Our OOFs pulled from the box and decoded — DONE
- `lgb_dense_ft_ce` (fine-tuned e5 + bge CE; this is the model whose TEST predictions exist:
  box `/data/amlc/output_lgb_dense_ft_ce/pair_probs.parquet`, fold-0 model): OOF macro F0.5 0.988577 (US 0.98781, IN 0.98972).
- `usin_llm` (+ Qwen3-4B feature): 0.989375 (US 0.98856, IN 0.99060). NO test predictions exist for this model (Qwen3-4B was
  never scored on US/IN test pairs; `exp26/f3/logs/usin_test_count.log` only counted 7.69M rows for scale).
- Both reproduce metrics.json exactly with the team decoder + one-parent (`scripts/s02_decode_oof.py`).

### R2 (18:47) FIRST RESULT — labelled overlap built; ADD rule passes the gate (India), US small positive
**Overlap O** = F6 HOLD ∩ our 300k OOF S1 = **30,106 S1 (US 18,067, India 12,039)**, 100,927 true pairs. Both systems are
clean on O (F6: HOLD never used for its retriever/rerankers/LightGBM; ours: O ⊂ the 300k, excluded from e5-FT, CE and
LightGBM training, OOF). F6 decisions on O = its v_scores p with F6's rule (best S1, p ≥ 0.5, p − p2 ≥ 0.3, caps 5/6).
**Estimator.** F6's HOLD universe only contains HOLD records + D_v orphans (half the orphans, 10% of other-S1 records), so
every system is scored through that same window ("vis"): TP exact; FP events only on D_v orphans (x 3.774 = F6's weight,
restores test orphan density) and on HOLD records of other S1 (x 10.0); 'spread' formula (each FP event stands for w events
on S1 with the same (tp, n)). Validation: our CE model's true full-universe OOF F on O is US 0.98755 / IN 0.99037; the
spread estimate at train density gives 0.98772 / 0.99075 (lin, F6's v1 estimator: 0.98881 / 0.99146 — optimistic).

**Head-to-head on O (vis, test exposure):** F6 is the stronger US/IN system. Ours minus F6: CE model −0.00244 US /
−0.00228 IN; LLM model −0.00168 US / −0.00154 IN. F6 finds more true pairs (98,282 vs 97,589 CE / 97,696 LLM of 100,927) at
equal visible FPs (F6 49 D_v + 6 other; CE 46 + 4).

**Disagreement anatomy on O (CE model):** both 97,232 pairs (99.99% TP). F6-only 1,105 pairs, 96% TP: 363 of them are
pairs our model scores 0.5–0.7 (98% TP — our decoder is too cautious there), 328 are outside our candidate set (94% TP).
Ours-only 511 pairs: at our p ≥ 0.9 with the vendor unassigned by F6, 96% TP among visible pairs.

**Rules measured (Δ US/IN F0.5 vs F6 on O, vis estimator, bootstrap se):**
| rule | added on O | visible TP / FP | Δ US | Δ India |
|---|---|---|---|---|
| ADD ours-CE p ≥ 0.90, vendor unassigned by F6 | 367 | 304 / 11 | +0.00009 (se .00024) | +0.00087 (.00037) |
| ADD ours-CE p ≥ 0.95 | 319 | 274 / 7 | +0.00012 (.00020) | +0.00090 (.00036) |
| **ADD ours-CE p ≥ 0.98** | 263 | 233 / 3 | **+0.00023 (.00012)** | **+0.00086 (.00036)** |
| ADD ours-CE p ≥ 0.99 | 247 | 221 / 2 | +0.00023 (.00011) | +0.00083 (.00036) |
| ADD ours-CE p ≥ 0.995 | 214 | 199 / 0 | +0.00026 (.00004) | +0.00108 (.00015) |
| ADD ours-CE = our decoder's selection (no p floor) | 499 | 360 / 35 | −0.00076 | −0.00074 |
| ADD ours-LLM p ≥ 0.98 (needs Qwen3-4B test scores; none exist) | 287 | 260 / 3 | +0.00035 (.00008) | +0.00091 (.00036) |
| DROP F6 pairs with ours-CE p ≤ 0.01 | −13 pairs | — | +0.00002 | +0.00054 (se .00035, ~13 pairs: noise) |
| DROP F6 pairs outside our candidate set | — | — | −0.00048 | −0.00041 |
- Cross-fitted threshold (choose t on one crc32 half of O, report on the other): CE ADD mean report **US +0.00020, IN +0.00082**.
- FP-side check on the full 300k OOF (larger sample for the rare FP events): weighted FP events of the ADD rule at CE p ≥ 0.98
  are 5.9 (US) / 7.9 (IN) per 10k S1 vs 4.2 / 3.1 on O → corrected gain ≈ **US +0.0002, IN +0.0007**.
- Why F6 rejected the added true pairs (CE p ≥ 0.98, visible): F6 p < 0.5 on its own top S1 (168; 165 TP), F6's top S1 is
  another S1 (47, all TP, 45 of them India), margin < 0.3 (9, all TP), S1 not in F6's candidates (12, all TP).
- Test transfer: the rule adds 3,764 US / 11,167 IN pairs on test = 102.6 / 166.0 per O-size vs 87 / 174 on O (similar mix).
**Verdict (gate: ≥ +0.0005 in one country without loss in the other): PASS on India (+0.0007–0.0009), US ≥ 0 (+0.0002).**
Expected LB ≈ 0.3827·0.0002 + 0.4675·0.00075 ≈ **+0.0004**. Ready files (US/IN only, apply on top of F6's US/IN rows):
`out/usin_add_ce_cal0.98.tsv` (14,931 adds: US 3,764, IN 11,167; columns s1_id, cand_id, country, cal) and the full US/IN
decision file `out/usin_decisions_F6_plus_ce0.98.tsv` (F6 US/IN rows + adds, 5,001,966 pairs; no vendor twice).
Variants: `..._cal0.99` (13,922 adds), `..._cal0.995` (12,372). Refinements (F6-empty S1 exclusion, SWAP) follow below.

### R3 (18:55) ADD rule ON TOP OF f6plus combiner A (coordinator request) — marginal shrinks, below gate
Setup: combiner A's cross-fitted HOLD p (`f6plus/work/hold_newp_A.parquet`), rule t 0.65 / m 0.4 / caps 5/6, evaluated on O in
A's own universe (F6 P2 IDX: 4,222,154 V rows = S1 index shrunk to test size, D_v lookalikes with a removed target dropped);
vis-spread estimator with P2 weights (D_v x 3.774; other-S1 HOLD records x test S1/HOLD S1 = 5.01 US / 9.17 IN).
Sanity: A vs F6 on O = US +0.00126 (se .00045), IN +0.00110 (se .00064) — consistent with f6plus's REPORT +0.0014.
| ADD (vendor unassigned by the base; "nonempty" = only S1 the base predicts non-empty) | base F6: ΔUS / ΔIN | base A: ΔUS / ΔIN | TP added on O (F6 / A) |
|---|---|---|---|
| ours-CE p ≥ 0.98, all S1 | +0.00023 / +0.00085 | +0.00016 / +0.00000 (se .00034) | 230 / 106 |
| **ours-CE p ≥ 0.98, nonempty** | +0.00023 / +0.00100 | **+0.00016 (se .00012) / +0.00032 (se .00005)** | 228 / 106 |
| ours-CE p ≥ 0.99, nonempty | +0.00023 / +0.00097 | +0.00015 / +0.00031 | 217 / 97 |
| ours-CE p ≥ 0.995, nonempty | +0.00025 / +0.00091 | +0.00019 / +0.00026 | 195 / 78 |
| ours-LLM p ≥ 0.98, nonempty (no test scores) | +0.00035 / +0.00105 | +0.00023 / +0.00035 | 256 / 121 |
Reading: A already recovers ~55% of the true pairs our ADD would add (106 of 228 remain). On top of A the ADD is still
positive in both countries (+0.00016 US / +0.00032 IN ≈ +0.0002 LB) but **fails the pre-registered gate** (needs ≥ +0.0003
in both, or ≥ +0.0005 in one). Adding to base-EMPTY S1 is where the risk sits (India all-S1 variant drops to 0.0000): if the
ADD is used at all, use the nonempty variant. On top of plain F6 the ADD passes (India +0.0010 nonempty, US +0.0002).

### R4 (19:02) Level-2 stack as the second opinion (learners' find: box exp26/stack, LALLF/LALLFR, CV 0.99035/0.99034) — ADD on top of A PASSES
Final arm A = f6plus HYBRID exactly as deployed on test (`hold_A_final_Y.parquet`: non-zone vendors keep F6 (0.5, 0.3) on F6 p,
zone vendors re-decided on combiner p with (0.65, 0.4), caps 5/6 jointly), A's P2-IDX universe, vis-spread estimator.
Level-2 OOFs decoded with the team decoder + one-parent reproduce the stack's CV exactly (LALLF 0.990354: US 0.98957, IN 0.99152).
Head-to-head on O: L2 alone is still weaker than F6 (−0.0008 / −0.0008) and than A (−0.0021 / −0.0019), but it is a much better
second opinion than the CE model: the ADD rule gains ~2x.
| ADD on top of A (vendor unassigned by A; S1 non-empty in A) | ΔUS (se) | ΔIN (se) | TP / visible FP / invisible on O |
|---|---|---|---|
| L2 LALLF p ≥ 0.95 | +0.00046 (.00011) | +0.00046 (.00007) | 240 / 6 / 22 |
| **L2 LALLF p ≥ 0.98** (t pre-registered from the CE analysis) | **+0.00047 (.00009)** | **+0.00045 (.00006)** | 207 / 3 / 14 |
| L2 LALLF p ≥ 0.99 | +0.00050 (.00007) | +0.00041 (.00006) | 190 / 1 / 12 |
| **L2 LALLFR p ≥ 0.98** (learners' recommended test variant) | **+0.00048 (.00009)** | **+0.00046 (.00006)** | 214 / 3 / 16 |
| L2 LADECF p ≥ 0.98 | +0.00031 (.00014) | +0.00041 (.00006) | 197 / 4 / 18 |
| same, CE model (for comparison) | +0.00016 (.00012) | +0.00032 (.00005) | 106 / 2 / 22 |
| L2 LALLF p ≥ 0.98, ALL S1 (incl. A-empty S1) | +0.00047 | +0.00013 (se .00034) | one D_v FP on an A-empty S1 costs IN 0.0003 |
| DROP A pairs with L2 p ≤ t (t 0.001–0.1) | −0.00001…+0.0002 | −0.00001…+0.0004 | ≤ 37 pairs; cross-fit −0.0002 / −0.00002: FAIL |
- Stability: LALLFR p ≥ 0.98 per crc32 half of O: (US, IN) = (+0.00044, +0.00055) and (+0.00052, +0.00037); LALLF: (+0.00044,
  +0.00051), (+0.00050, +0.00038). Every half passes ≥ +0.0003 in both countries.
- FP-side check on the full 300k OOF (A-unassigned visible FPs, weighted per 10k S1) at p ≥ 0.98: LALLF US 2.8 / IN 4.8
  (O: 6.3 / 3.1) → corrected gains ≈ US +0.00054 / IN +0.00042. LALLFR US 3.1 / IN 4.1.
- Cross-fit over the full grid t ∈ {0.90..0.995} is noisier (US +0.00035 / IN +0.00025) only because one half picks t = 0.90;
  restricted to t ≥ 0.95 every choice passes.
**Verdict: ADD(L2 LALLFR, p ≥ 0.98, vendor unassigned by A, S1 non-empty in A) on top of A PASSES the gate (≥ +0.0003 in both):
≈ US +0.0005, IN +0.00045 → ≈ +0.0004 LB.** Needs L2 TEST probabilities (learners checking feasibility) + A's test decisions.

### R5 (19:04) Everything else tried on top of A (+ ADD) — all FAIL; totals vs F6
All on O, final hybrid A, IDX universe, vis-spread; base = A + ADD(L2 LALLFR ≥ 0.98) unless stated.
| rule | ΔUS | ΔIN | verdict |
|---|---|---|---|
| 2nd-tier ADD: L2 p ≥ 0.9 and A's own p ≥ 0.1 (A unsure) | +0.00005 | +0.00006 | FAIL (too small) |
| 2nd-tier ADD: L2 p ≥ 0.8 and A p ≥ 0.05–0.3 | −0.00024…−0.00029 | −0.00013…−0.00017 | FAIL |
| source-split prior: L2 p ≥ t (0.5–0.95) for a candidate whose source is missing from A's set | −0.0002…0.0000 | −0.0003…+0.00005 | FAIL |
| SWAP (A gave v to s', L2 ≥ 0.98 says s) | 0 cases on O | | n/a |
| DROP A pairs with L2 / CE / LLM p ≤ t | cross-fit −0.0002 | −0.00002 | FAIL |
| 1/k pool (empty-address shared-name vendors) | not attempted: round-1 showed ≤ +0.0002 even with oracle counts | | — |
Totals vs F6 on O: A alone US +0.00126 / IN +0.00110; A + ADD(CE ≥ 0.98) +0.00141 / +0.00142; **A + ADD(L2 LALLFR ≥ 0.98)
+0.00174 / +0.00156 (≈ +0.0014 LB)**. Without A: F6 + ADD(L2 ≥ 0.98) +0.00055 / +0.00111; F6 + ADD(CE ≥ 0.98) +0.00023 / +0.00100.
Expected test volume of ADD(L2 LALLFR ≥ 0.98) on top of A (from O): 80.8 adds per 10k US S1, 72.3 per 10k India S1 → ≈ 5.4k US +
5.9k IN ≈ 11k pairs. A test count far outside ~0.6–1.6x of that is a red flag (calibration shift) and should be checked first.

### R6 (19:07) Robustness of the passing rule (ADD L2 LALLFR ≥ 0.98 on top of A)
- Invisible adds on O (vendors outside A's HOLD window): 11 D_mt orphans + 5 ENC/MT records, vs 3 visible D_v orphans. At
  L2 p ≥ 0.98 the FP-side pairs of O split D_v 9 (5 already taken by A as its own FP) vs D_mt 16 — consistent with random
  halves (binomial p ≈ 0.2), so the vis estimator's premise holds; the excess D_mt is mostly noise.
- **Pessimistic bound** (every invisible add counted as a false positive at face value, orphans x 1.887 test density,
  other-S1 records x 1, A blocking none of them): **US +0.00041, IN +0.00023** (LALLFR) — still positive in both countries;
  the CE-model ADD under the same bound is US +0.00009 / IN −0.00008 (i.e. CE on top of A is not safe).
- FP-rate cross-check on the full 300k OOF moves the principled estimate to ≈ US +0.00055 / IN +0.00044.
- Reading: principled estimate passes (≥ +0.0003 both); worst-case bound is still positive both (+0.0004 / +0.0002).
- Anatomy of the 233 pairs the rule adds on O: 197 are in A's Qwen zone (A re-decided and still rejected; 195 TP, 2 D_v FP);
  15 have S1 outside F6's candidate list for the vendor (15 TP); 5 are non-zone (4 TP); 16 are vendors outside the HOLD window
  (11 D_mt orphans + 5 other-S1 records — structurally never TP). Visible precision 214/217 = 98.6%. By type: vendor with
  empty address 11 (64% TP), same core name 130 (92%), Indic vendor name 14 (86%), same house number 70 (86%).
  FP examples (all near-identical templated names at the same street, i.e. another S1's record or a decoy): "Johnson Keystone
  Freight Inc., 24 Overhill Ave" ← "Johnson Freight Keystone Inc, 26 OVERHILL AVE"; "Finn, Gillette and Bryant LLC, 8 Ward St" ←
  "Corp Finn, Gillette and Bryant, 1 WARD STREET". TP examples: "Mountain Diamond Creative Inc, 380 Kent Ave" ← "Mountain
  Diamonod Creative Inc, 389 Kent Avenue"; "Mas Medical Centre Ltd, 25 D LIG DDA Flat" ← "mmcentre.com, #25 D LIG DDA FLAT".
  Realistic cost of the 16 invisible adds on test (A would claim ~2/3 of such orphans itself, as it does for the visible
  D_v ones, and most other-S1 records) sits between the vis estimate and the pessimistic bound → expected ≈ US +0.00045,
  IN +0.0004.

### R7 (19:25) F6's own P2 protocol (coordinator request): eb estimator, IDX universe, F6's TUNE/REPORT halves, scored on O
A vs F6 on O: TUNE US +0.00136 / IN +0.00126; REPORT US +0.00134 / IN +0.00100.
| ADD L2 LALLFR p ≥ t on top of A (A-unassigned vendor, A-non-empty S1, caps 5/6/11) | adds (TP / D_v FP) | TUNE ΔUS / ΔIN | REPORT ΔUS / ΔIN |
|---|---|---|---|
| 0.90 | 273 (267 / 6) | +0.00019 / +0.00051 | +0.00078 / +0.00054 |
| 0.95 | 245 (240 / 5) | +0.00011 / +0.00050 | +0.00072 / +0.00049 |
| 0.98 | 217 (214 / 3) | +0.00024 / +0.00043 | +0.00064 / +0.00049 |
| 0.99 | 187 (186 / 1) | +0.00025 / +0.00037 | +0.00064 / +0.00041 |
| 0.995 | 161 (161 / 0) | +0.00045 / +0.00031 | +0.00043 / +0.00040 |
**Threshold chosen on TUNE only: t = 0.995 → REPORT ΔUS +0.00043, ΔIN +0.00040 → PASS (≥ +0.0003 in both).**
(Reverse check: chosen on REPORT → t = 0.90 → TUNE US +0.00019 / IN +0.00051, passes the one-country clause.)
Shipped threshold: **0.995**.
