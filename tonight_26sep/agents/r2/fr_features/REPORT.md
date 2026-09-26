# fr_features — France-model feature fixes (round 2), 26 Sep 2026

Status: DONE 19:30 IST. Verdict: fr_all PASSES all three gates (see RESULT 2).

## Pre-registered gates (written before any run)
- G1 India rehearsal (train US only -> score India with labels, Q_India recipe; baseline 0.96755 recorded / re-run base
  measured in the same batch): variant must not lose vs the same-batch base (delta >= 0) and ideally gains >= +0.002.
- G2 France-route CV on US/IN (5-fold, 300k S1, fv2 recipe; v2 = 0.98913): must not drop by more than 0.0005.
- G3 France, label-free only (never tuned on): pairs/S1, empty-S1 share, accepted pairs in decoy cells (same street,
  vendor number = S1 number + k, k in {1,2,3,4,5,7,9,11,13,21}), mirror meter (+k minus -k selected pairs), unique-name
  empty-address acceptance. Reported vs France v2; a variant that raises the mirror excess is not shipped.

## What I changed (code copy: code/repo = f2 code/repo + FRF_SIDE side-table join in scripts/mech_run.py; features: code/frfeat.py)
Side features (label-free, per country, computed on the rows of each table; France from France test records only):
- Shift set, signed, any number: mx_fs_dno (signed first-number shift), mx_fs_first_pos / _neg (dno in +SET / -SET,
  SET = {1,2,3,4,5,7,9,11,13,21}), mx_fs_any_pos / _any_neg (an S1 number missing from the vendor with a vendor number at
  n+k / n-k, all numbers), mx_fs_all_eq, mx_fs_n_miss. (Old mx_num_shift_* kept.)
- Added-word ROLE from the address instrument: score(t) = log2 of (rate t is added on same-street pairs at number S1+k,
  k in SET) / (rate at the same number), per country, min 30 occurrences: mx_rw_add_max, mx_rw_add_min, mx_rw_drop_max.
  France roles recovered without labels: holding 6.1, distribution 5.7, international 5.4, participations 5.4,
  etablissement 4.7, snc 4.6 (decoy-only); developpement 3.1, groupe 2.8, france 2.3 (dual); fils -1.8, association -2.0,
  cie -1.5, associes -1.5, services -1.2 (true-copy noise). US: group 4-5, holdings 7.8, midtown 8.5 ...; India: enterprises
  4.0, ventures 3.9, industries 3.9, holdings 3.9, exports 3.8.
- Name/address frequency as raw counts (AMLC_FREQ_RATE=0) instead of per-million rates.

## France v2 baseline, label-free (dashboard code/dash.py, code/cells.py; 18:55 IST)
| file | pairs/S1 | empty S1 | sel same-no | sel +k | sel -k | mirror excess | +k & decoy/dual word | uniq-name empty-addr accept (n=17,388) |
|---|---|---|---|---|---|---|---|---|
| v2 | 3.2367 | 0.0577 | 659,923 | 2,118 | 1,250 | 868 | 909 | 0.631 |
| v2_nollm | 3.2365 | 0.0553 | 661,385 | 4,103 | 935 | 3,168 | 1,672 | 0.621 |
- v2 already rejects shifted decoys: the whole mirror excess is at +1/+2 (622/714 vs 190/205 at -1/-2); k>=3 has no excess.
  So the shift-set fix can remove at most ~900 France FPs (~+0.0006 France).
- Recall gaps visible without labels: unique-name empty-address vendors accepted 63% (US/IN analog ~97% true);
  same-number pairs with one word added and one dropped: 126,708 pairs, 54% accepted (category->suffix swaps such as
  club->fils 90%, club->services 96%, comite->fils 73% accepted; category->category club->ecole 4%, club->amicale 8%).
- Side finding: in the France-route TRAIN table (w50 train candidates) 42% of negative candidates are empty-address vendors
  (France test candidates: 2.7%; India rehearsal table: 1-2%); a large train/test covariate shift in that table.

## RESULT 1 (19:10 IST): fr_all = v2 + side features (shift set + word roles) + raw frequencies
- France-route CV (US/IN, 5-fold, 300k S1, same folds/flags as v2, 8 workers): **0.98925** vs v2 0.98913 (+0.00012) -> G2 PASS.
  New features in the gain top-10: mx_fs_first_pos 0.44%, mx_fs_any_pos 0.37% (ranks 5 and 6), mx_rw_add_max 0.08%.
- France label-free (G3), fr_all vs v2:
| file | pairs/S1 | empty S1 | sel same-no | sel +k | sel -k | mirror excess (+k minus -k) | +k & decoy/dual word | uniq-name empty-addr accept |
|---|---|---|---|---|---|---|---|---|
| v2 | 3.2367 | 0.0577 | 659,923 | 2,118 | 1,250 | 868 | 909 | 0.631 |
| fr_all | 3.3185 | 0.0563 | 671,931 | 1,326 | 1,464 | -138 | 105 | 0.956 |
  Net +21.2k selected pairs (+23.4k gained / -2.2k lost). Gains: +5.7k unique-name empty-address vendors (US/IN analog
  P(true) 0.97-0.98), +7.0k same-address complete renames (vendor = new brand name, same street+number; LLM median logit
  1.8, CE 0.87; US/IN labelled analog cell P(true) 0.72-0.78; driven by raw address/name counts: a France-unique address
  was 3.85/M = "crowded" in US-train terms), +4.1k same-address noise-suffix additions/swaps, +0.7k other empty-address.
  Losses: -700 dual-use word at +k (US analog P(true) 0.008), -985 total at +k.
  k-histogram/S1 (1..6+): v2 .075/.194/.253/.208/.128/.085 -> fr_all .068/.185/.248/.213/.134/.096
  (generator invariant 1: .054, 2: .17, 3: .24, 4: .22, 5: .15, 6+: .11 -> fr_all moves toward it on every bin).
- pair_probs: /home/arush/amlc_ws/agents/r2/fr_features/runs/fr_all/fr_pred/pair_probs.parquet
  (matching_results.tsv next to it; 860,982 matched ids, 244,846 non-empty S1).
- India rehearsal (G1) for the same change: running on the box (base re-run there = 0.96773).
- Agreement with the current best France file (heur/subs/matching_results_F6_R14_KA_fill.tsv, France part 867,171 pairs,
  3.342/S1; code/vs_f6.py): v2 = both 820,757 / ours-only 19,003 / F6-only 32,286; **fr_all = both 838,667 / ours-only
  22,315 / F6-only 14,376**. fr_all's gains are mostly pairs the F6-based file also selects (F6-only shrinks by 17.9k):
  unique-name empty-address F6-only 6,392 -> 759; same-address token-changed pairs F6-only 16,344 -> 6,675; +k shifted
  ours-only 1,908 -> 1,121 (F6 file selects 570 at +k).

## RESULT 2 (19:25 IST): India rehearsal (G1) and ablation
India rehearsal, same batch on the box (Q_India table/folds/flags, train US only, --workers 4):
| run | India F0.5 | precision | recall | FP pairs | US OOF |
|---|---|---|---|---|---|
| in_base (re-run of Q_India, recorded 0.96755) | 0.96773 | 0.9904 | 0.9255 | 3,146 | 0.98658 |
| in_all (same three changes as fr_all) | **0.96859 (+0.00086)** | 0.9909 | 0.9266 | 3,032 | 0.98654 |
- G1: no loss -> PASS (the +0.002 stretch goal is not reached).
- Labelled cells (code/india_eval.py): FP at +k shifted numbers 318 -> 163; unique-name empty-address acceptance 0.957 ->
  0.979 at unchanged precision (0.993 -> 0.992); TP +634 overall. The label-free meters point the same way as on France.
- France-route ablation fr_freq (raw frequencies only, no side features): CV 0.98908; France pairs/S1 3.3208, uniq-name
  empty-address 0.955, but mirror excess 868 -> 1,404 and +k decoy/dual-word 1,043. The side features are what remove the
  shifted decoys (fr_all: mirror -138, +k decoy/dual-word 105). Other ablations were stopped to free shared CPU/RAM.

## Verdict and deliverable
- fr_all passes G1 (India +0.00086), G2 (CV 0.98925 vs 0.98913) and G3 (France: mirror excess 868 -> -138, +k decoy/dual
  words 909 -> 105, unique-name empty-address 0.63 -> 0.96, k-histogram closer to the generator on every bin, 17.9k fewer
  pairs that only the F6-based best file selects).
- Not tuned on France. Whether it beats the F6-based France file is for a France-only LB probe to decide.
- Files: France selection (s1_id, cand_id): out/fr_all_france_selected.parquet (860,982 pairs, 244,846 S1, one parent per
  vendor); full pair_probs (s1_id, cand_id, raw, cal, selected): runs/fr_all/fr_pred/pair_probs.parquet;
  matching_results: runs/fr_all/fr_pred/matching_results.tsv. Model: runs/fr_all (5 fold models, calibrator, features.json).
- Reproduce: work/run_side.sh (side tables, ~2 min), work/run_fr.sh fr_all 0 1 (train + France predict, ~21 min at 8 threads).
