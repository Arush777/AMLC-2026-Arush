# AMLC 2026 — experiment registry, 26 Sep (updated as results land; times IST)

Goal: beat ~0.988 on the LB. US/IN ≈ 0.989 (capped near 0.990–0.991: 79% of remaining misses are empty-address
vendors whose name several S1 share). France ≈ 0.938 → the gap. LB = 0.3827·US + 0.4675·IN + 0.1498·FR.

Gate for anything France-related: leave-one-country-out (LOCO) on STOCK-e5 candidates (clean), real labels,
must improve BOTH directions (train US → score India; train India → score US). Baseline V0 re-run in E1.
Gate for US/IN: 5-fold CV on the fixed 300k S1 / folds ≥ 0.98859 (models/dg_ft_ce).

## France track — "pipeline for any country without labels"

| ID | Hypothesis being tested | How | Where | Status / result |
|---|---|---|---|---|
| E1 loco-ablate | The scorer transfers badly because 69% of its gain is an e5 cosine never trained on the target language; string/address features transfer better | LOCO V0 (all features) vs V1 (no e5 sims) vs V2 (no e5, no BM25) vs V3 (V1 + country-specific drops); + label-free prior matching (match target empty-rate to source OOF) | box | running |
| E2 self-train | The model can learn target-country patterns from its own confident pseudo-labels | LOCO: round0 → pseudo-label target (cal ≥ .9 & selected / cal ≤ .02) → retrain → rounds 1–2 | box | dev check (20k S1, not a result): 0.898 → 0.870 (worse); full run running |
| E3 forensics | Decoys come from a small, country-specific vocabulary (added word / category swap / number shift) that our France scorer cannot know | Train P(true) per address×name pattern and per added/replaced word, US vs India; same patterns on France test for our and Anupam's file | box | running |
| E4 fr-diag | France predictions deviate from what the shared generator implies (over-prediction, recall gap) | Match-count histograms vs US/IN, candidate coverage of Anupam's France pairs, singleton disagreements, shift what-ifs | box | running |
| E5 ce-loco | A cross-encoder trained on one country transfers to another; a multilingual one (bge-reranker-v2-m3) transfers better than bge-reranker-base | Train CE per country (S1 outside the LOCO universe), score the universe, LOCO fusion with CE features | HF GPU + box | running |
| E6 llm-ce | An LLM cross-encoder (Qwen3-4B + LoRA, Apache-2.0) transfers far better (world knowledge of French addresses/legal forms) | Same LOCO design as E5; plus production model trained on US+IN scoring the France w50 candidates | HF GPU | running |
| E7 fr-recall | France loses recall on renames/acronyms at the same address; exact canonical address blocking recovers them cheaply | French-aware address key (street types, bis/ter, number formats); recall on train, France recovered pairs, LOCO with block candidates | box | running |
| E8 dg-methods | Principled DG makes features country-invariant | LOCO: per-country rank normalisation, covariate-shift importance weighting, both, monotone constraints | HF lane | running |

## US/IN track

| ID | Hypothesis | How | Where | Status / result |
|---|---|---|---|---|
| U1 submission A | Averaging the 5 fold models + per-million frequency rates removes test-size shift (US test tables half of train) | dg_ft_ce (CV 0.98859) 5-fold test predict; France rows unchanged from the 0.9812 file | HF lane | building — ETA 09:15 |
| U2 ce-m3-prod | A stronger multilingual CE (bge-reranker-v2-m3) adds signal over CE v1 | Train on the CE v1 pairs, score held-out + test, LightGBM with m3 (and v1+m3) features | HF GPU + box | running |
| U3 stacking | A level-2 context model (neighbourhood + cluster-coherence features over OOF level-1 probs) fixes decoys the pairwise model misses | Leak-free stacking on dg_ft_ce OOF, same folds; LOCO transfer check | HF lane | running |

## Infrastructure
| ID | What | Status |
|---|---|---|
| I1 | HF CPU lane (48-vCPU jobs, private repo Arushhh/xw-lab) — relieves the saturated box (load ~30 on 16 vCPU) | building |
| I2 | LB forecaster from the 5 scored TSVs (0.922/0.955/0.965/0.9812/0.98186), leave-one-out validated | building |
| I3 | S3 backup of weights (done), LightGBM models (done), data for a 2nd box (done), embeddings (in progress) | mostly done |

## Hard requirements every shipped idea must satisfy (problem statement + organiser update)
1. matching_results.tsv: one row per test S1 (1,732,544), S2/S3 ids only, no duplicates; validator PASS with --check-ids.
2. candidate_pairs.tsv from the SAME run = exactly the pairs the final model scored; every match ⊆ candidates.
   Organisers analyse recall ceiling + reduction ratio; a smaller candidate set per S1 ranks higher (25 Sep update):
   report candidates/S1 for every pipeline; exact-address blocking must stay small (cap per S1).
3. Country is an open set: no hard-coding / filtering / one-hot to {US, India}. The unseen-country route must be
   triggered by "country has no training labels", never by the string "France"; prefer dropping the `country`
   categorical in that route (V3 tests the cost).
4. Models MIT/Apache-2.0, ≤ 8B params: e5-large (MIT), bge-reranker-base (MIT), bge-reranker-v2-m3 (Apache),
   Qwen3-4B (Apache). No Llama/Gemma; Qwen3-8B (8.2B) avoided.
5. Final zip: code/business_entity_resolution/{src, README.md (end-to-end reproduction), requirements.txt pinned},
   Documentation_template.md, output/ from one run. Any HF-job step must be reproducible from the zip's code.
6. Transductive, label-free use of test records (pseudo-labels, per-country statistics) is not forbidden; disclose it.

## Decision points
- ~09:30: E1–E4 → choose the France scorer family → build France pipeline v1 → submission B (~11:30).
- ~12:30: E5–E8 → France pipeline v2 → submission C. U2/U3 → US/IN upgrade on top.
- Submission A (US/IN only, France unchanged) ~09:15 — isolates the US/IN effect.

## Results log
(filled in as each experiment reports)

- 07:27 IST — GROUND TRUTH (train gt, all 2.2M S1): the generator's match-count distribution is country-invariant.
  India / US: singleton rate 0.055878 / 0.055828, mean matches 3.4645 / 3.4591, mean non-empty 3.670 / 3.664,
  S2 share 0.4851 / 0.4846, identical k-histogram to 3-4 decimals (k=2 .1698/.1702, k=3 .2400/.2409, k=4 .2193/.2194).
  Vendors per S1: train 4.68 / 4.67; test France 5.53, India 5.82, US 5.76 → with 3.46 true matches per S1, test has
  ~2.1-2.4 orphan/decoy vendors per S1 vs ~1.2 in train (≈2x decoy density).
  Implication: France's TRUE singleton rate ≈ 5.58%, true pairs ≈ 3.46/S1 (≈898k). Our 0.9812 France: 4.65% empty,
  3.446 pairs/S1 (894,006) vs US/IN rows of the same file 5.74% empty, ~3.37/S1 → France over-predicts by ~0.08-0.15
  pairs/S1 (~20-40k likely-false pairs, inferred) and ~2.7k likely singletons get a match (score 0 instead of 1,
  ≈ -0.010 France / -0.0016 LB, inferred). Anupam's France: 5.50% empty, 3.373/S1 (matches the invariant).
  → France fixes are judged against this invariant plus LOCO; the decoder can be anchored to it (label-free, grounded).
- 07:25 IST — E2 dev check only (20k S1): self-training round1 0.870 < round0 0.900; conservative shift -1.0 0.918.
- 07:42 IST — E1 V1 (encoder-free) LOCO: India 0.90778 (baseline 0.91202), US 0.95908 (0.96070) → WORSE both ways.
  Hypothesis "the e5 cosine breaks transfer" REFUTED. Speculative France v1 build stopped; its 2 HF jobs cancelled.
- 07:50 IST — LOCO ERROR ANATOMY (ground truth, /data/amlc/exp26/anatomy/run.log): train US → India: 25,617 FP,
  precision .937; FP concentrated in same-address one-word replacements (A1×N5 3,576, A3×N5 3,574), added words
  (A3×N2 3,589, A1×N2 2,181) = India decoys = CATEGORY-WORD SWAPS ('Premier Engineering'→'premier consulting').
  Train India → US: errors = US decoy style (number shift + legal change). ROOT CAUSE: same generator operations,
  country-specific rates/vocabulary → P(true|pattern) not transferable.
- 07:55 IST — forensics (France cells, /data/amlc/exp26/forensics): 'same street+number, category swap freq→freq':
  train P(true) India 0.003 (n=1,443), US 0.233 (n=30); our France accepts 34,668 (Anupam 14,848) → est. ~18-30k
  false France pairs. Anupam-only France gains: acronyms/renames at same address (~4.5k + 2.7k est. true).
- 08:10 IST — LABEL-FREE word classes (token_ratio.parquet): category words ratio(vendor/S1 freq) ≈ 0.8-1.1 in all
  countries; generator-injected words ≫ 1 (FR: participations 4921, holding 356, distribution 96, associes 76,
  international 31, developpement 11, groupe 4.7). Decoy words' ratio rises train→test (2× decoy density).

## New tracks (launched 08:15 IST)
| ID | Hypothesis | How | Status |
|---|---|---|---|
| F1 mechanism features | Features describing the generator OPERATION (category swap via label-free word classes, injected-word ratio, number-shift signature, legal pattern) transfer across countries where pattern rates do not | mx_* features (features.py carries mx_ columns), France-route CV vs 0.98535, LOCO both ways vs V0, France file + invariant check | running |
| F2 transplant France set | Real labelled US/IN pairs re-rendered in French vocabulary (same operation, same label) teach French surface forms without inventing rules | word-class rank maps; sim-to-real GATE: US→India transplant must beat US-only on real India; if PASS → CE fine-tune with France transplant | running |

## Results (continued) — France pipeline, 26 Sep late morning (IST)
- 10:12 F2 (FR-CE bge copy fine-tuned on real US/IN + France-realistic transplant v2 (30%) + 5% France anchors; France LightGBM + mx features):
  France CV 0.98805 (old w50 0.98535, F1 mx-only 0.98718); FR-CE real US/IN val AUC 0.99791 -> 0.99804 (no drop);
  France empty 5.49%, 3.24/S1; -24,055 same-address category swaps; pair md5 3c2b7569 (validator PASS). Forecast 0.9820-0.9829.
- 11:11 F2.1 (v2c data, cell_ok filter, reweighted to real France cell mix): CV 0.98796, 94.3% identical France sets -> no gain.
- 11:30 LLM cross-encoder (Qwen3-4B LoRA) LOCO: US->India fusion 0.9119 -> 0.9601 (+0.048), India->US 0.9598 -> 0.9625 (+0.003);
  bge-base +0.009/-0.036, bge-m3 +0.044/-0.035 -> the LLM is the only feature improving both directions. India precision .928 -> .981.
- 12:00 F3 = F2 + LLM feature: France CV 0.98909 (mx_llm 78.6% gain); France empty 5.76%, 3.23/S1; category swaps accepted 14,204;
  pair md5 c5067d4f (PASS). Agreement with F6 (0.9872, teammate) France F0.5 0.9553 (0.9812: 0.9257, F2: 0.9452).
  Projected LB 0.984-0.986 (< F6 0.98725) -> not submitted alone.
- Teammate F6 = 0.987252 (US/IN listwise bge-reranker-v2-m3 + specialists, +0.0039 US/IN; France: canonicaliser + core-name
  reranker, t 0.60). Now running: F6+F3 ensemble variants; F3.1 = FR-LLM with F6 canonicaliser; Qwen3.5-4B LOCO head-to-head.
