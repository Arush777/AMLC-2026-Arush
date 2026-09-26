# AMLC 2026 — state of work (facts only), 26 Sep 2026 ~16:20 IST

This is a factual briefing. It deliberately contains no proposed solutions: your job is to think.

## 1. The competition
- Task: for each company in Source 1 (S1, clean, deduplicated), return the set of Source 2 / Source 3 vendor records
  (S2/S3: noisy name, address, country only) that are the same business (0..11 per company). Test adds **France**, a
  country with **no training labels**.
- Metric: macro F0.5 over all test S1 (precision weighted 2x); an S1 with no true match scores 1.0 if predicted empty,
  0.0 otherwise.
- Leaderboard: **LB = 0.3827·US + 0.4675·India + 0.1498·France** (weights = test S1 shares; macro F0.5 is a per-S1 mean,
  so the country parts add exactly). +0.001 on US/IN combined = +0.00085 LB; +0.01 on France = +0.0015 LB.
- Rules: models MIT/Apache-2.0 and <= 8B parameters (Qwen3.5-4B, Qwen3-4B, e5, bge are fine; no Llama/Gemma).
  5 submissions/day; only the user submits. Deadline **27 Sep 2026 23:59 IST (~31 h from now)**, including the final zip:
  reproducible code + matching_results.tsv + candidate_pairs.tsv from the same run + methodology doc. Organisers also
  review candidate_pairs.tsv and the code: blocking must scale (no all-pairs) and a smaller candidate set per S1 ranks
  higher beyond the LB. Label-free (transductive) use of test records is allowed if disclosed.

## 2. Dataset facts (measured)
- Train: S1 2,206,821 (US 60%, India 40%), S2 5,034,616, S3 5,285,603, 7,638,365 true pairs. Test: S1 1,732,544
  (India 47%, US 38%, France 15% = 259,452), S2 4,887,273, S3 5,082,316. Records: entity_id, business_name,
  business_address, country.
- Every vendor record has at most one S1 parent; 26% of train vendor records are orphans; country always agrees in a pair.
- Generator invariants (train; US and India identical to 3–4 decimals): 5.58% of S1 have no match; 3.46 true matches
  per S1 (3.67 among non-empty); k-histogram 1: 5.4%, 2: 17%, 3: 24%, 4: 22%, 5: 15%, 6+: 11%; S2 share 0.485.
- Vendors per S1: train 4.68; test France 5.53, India 5.82, US 5.76 → ~2.1–2.4 unmatched vendors per S1 in test vs ~1.2
  in train (about twice the decoy density).
- The data is synthetic, from one generator. Names are templated (39% of S1 share an exact normalised name, e.g.
  "primary care group" x253; 109k distinct name tokens). Addresses are discriminative (5% shared). No postal codes.
- Noise on TRUE pairs (train): identical after normalisation 26%, legal-suffix-only change 23%, Indic script 7% (23% of
  India S2 names), domain form ("duttainternationalschool.com") 5.6%, complete rename 2.9%, former name ("X f/k/a Y")
  1.5%, typos ~11%, word add/drop 12%. 14% of true pairs share no name token, 4% no address token, 0% neither.
  Address: empty 4.4%, components dropped 11%, street number differs in 10% (US) / 21% (India) of true pairs.
- Unmatched vendors are designed DECOYS: near-duplicates of an S1 record with the house number shifted by a few (4836 vs
  4823, A-65 vs A-63) and usually an added word (Trading, Holdings, Partners, Enterprises; France: "France",
  "Participations", "Holding", "Distribution", "Associés"), or a category-word swap ("Premier Engineering" → "premier
  consulting"). The same operations appear in every country with country-specific rates and vocabulary: e.g. pattern
  "same street+number, category-word swap" has P(true) = 0.003 in India (n=1,443) vs 0.233 in US (n=30).
- Train P(true | pattern), pooled: same street+number & identical name .997; one word swapped .980; one word added .933;
  no shared name word (rename/initials) .782; same street, other number & identical name .54, word swapped .50, word
  added .077; different address & identical name .146.
- France: 3 régions, 4 départements, 15 cities; 96% of S1 addresses have 3 comma parts; legal forms SARL/SAS/EURL/SA/
  SASU/SCI; vendors abbreviate street types (R., Av, Bd, Imp.) and give a département (32%), a région (32%) or nothing
  (36%) instead of a state; very crowded: 43.5 S1 per street (US/IN 17.5), 4.2 same-address unrelated-name pairs per S1
  (0.57). Label-free vendor/S1 token-frequency ratios single out generator-injected words (FR: participations 4921x,
  holding 356x, distribution 96x, associes 76x, international 31x; normal category words ≈ 0.8–1.1).

## 3. Current system
1. Normalise: accents, mojibake, legal-form extraction, street types, state/city canonicalisation, France région fill
   (norm_v2), Indic transliteration lexicon.
2. Candidates: dense retrieval, multilingual-e5-large: top-30 by full text + top-10 by name per S1 (~36/S1). Stock e5;
   fine-tuned e5 (US/IN route); "w50" = 0.5·stock + 0.5·fine-tuned weight average (France route).
3. Pair features (~70–80): rapidfuzz string sims (name, address, cross-field), IDF token overlap, number/street/city/
   state agreement, frequency features, competition margins (S1 side and vendor side: rank, gap to runner-up), e5
   cosines, BM25, source; the France route adds label-free "mechanism" mx_ features, a French cross-encoder, and an LLM
   logit.
4. Cross-encoders: bge-reranker-base fine-tuned on US/IN pairs (val AUC 0.9979; in the US/IN model it takes 77.7% of the
   LightGBM gain); bge-reranker-v2-m3 fine-tuned; a French bge copy fine-tuned on US/IN + French-rendered pairs.
5. LLM cross-encoder: Qwen3.5-4B (or Qwen3-4B) + LoRA r16 on attention/MLP (+ Gated-DeltaNet) projections; input
   'A: <name | address>\nB: <name | address>', one logit from the last token via a linear head, BCE on labelled pairs.
   Adapters: xw-q35-pr (Qwen3.5, 500k US+IN pairs, val AUC 0.9982), xw-q35-us (Qwen3.5, 200k US pairs; val AUC US
   0.99976 / India 0.99774), xw-q4a-pr (Qwen3-4B US+IN), xw-frllm-a / xw-frllm-canon-a (Qwen3-4B continued on French-
   rendered / canonicalised data: real US/IN val AUC 0.99812 → 0.99837, French-rendered val AUC 0.968 → 0.991; per the
   user this French fine-tuning did not deliver a real France gain).
6. Fusion: LightGBM (5-fold GroupKFold by S1), isotonic calibration on OOF, decoder = exact expected-F0.5 subset per S1
   (empty allowed) + one parent per vendor. In the France model F3 the LLM feature takes 78.6% of the gain.
7. Submission = US/IN rows + France rows (can come from different systems).

## 4. Results (measured)
- LB history: 0.922, 0.955 (external), 0.965 (ours), 0.9812 (ours), 0.98186 (teammate Anupam), **0.98725 (teammate
  F6, team best: US/IN ≈ 0.990, France ≈ 0.971)**. F6's US/IN + our France model F3 = 0.9868 → our France ≈ 0.968.
  LB top ≈ 0.99. F6 = US/IN listwise bge-reranker-v2-m3 + specialists (+0.0039 US/IN); France = canonicaliser
  (département→région, R./Av./Bd→rue/avenue/boulevard, core name without legal form) + core-name reranker (t 0.60).
- US/IN 5-fold CV on a fixed 300k-S1 set: stock e5 0.97468; fine-tuned e5 0.98772; + bge CE 0.98859; + Qwen3-4B
  feature 0.98937. 79% of the remaining US/IN false negatives are empty-address vendors whose name several S1 share
  (calibrated ≈ 1/k).
- Unseen-country rehearsal ("India proxy"): train on US only, score India with real labels (300k-S1 universe, fixed
  folds, stock-e5 candidates, 120,228 India S1). Fusion without LLM 0.9119; + bge-reranker-base 0.921; + bge-v2-m3
  0.955; + Qwen3-4B 0.9601; + Qwen3.5-4B **0.96755** (precision 0.991, recall 0.924; the decoder expected 0.98323). The
  same model on US out-of-fold: 0.98647. Oracle calibration with India labels: 0.96810 (+0.00055). Perfect decisions on
  the same candidates: 0.9878. Reverse direction (India → US): 0.9607 without LLM, 0.9625 with Qwen3-4B. Pair-level
  transfer of other CEs (US→IN / IN→US): bge-base +0.009 / −0.036, bge-m3 +0.044 / −0.035, LLM +0.048 / +0.003.
- France recall vs invariants: F6 France predicts 3.30 pairs/S1, F3 3.23/S1, vs 3.46 true/S1 in the generator →
  ~43–60k true France pairs missed (inferred).

## 5. Tried, with outcomes
- Fine-tuned e5 alone for France retrieval: French retrieval collapsed (top-1 .978 → .854); the 50/50 weight average
  fixed it (and is the France route).
- Threshold/logit shift tuned on a synthetic French bench: good on the bench, mostly decoys on real test (synthetic
  lookalikes ≠ real decoys; the bench is only good for coarse screening).
- French-aware bge CE v2 (French-rendered US pairs): rejected (by train pattern rates ≈ −500 TP / +14.6k FP on France).
- Train pattern rates applied to France: over-rated our France (LB disagreed).
- Encoder-free fusion (no e5 cosines): worse in both LOCO directions.
- Self-training on target pseudo-labels: 0.90 → 0.87 (dev check).
- Co-training (two independent US-only systems label India where they agree → LightGBM student): 0.954–0.969 vs
  0.96755 → failed. Agreement pseudo-positives are 99.5% precise and cover 92.6% of true pairs, but the 22–29k true
  pairs making up the recall gap are exactly where the teachers disagree.
- Two LLM features in one fusion (Qwen3.5 + Qwen3-4B): +0.0003. Post-hoc up-weighting of the CE (p = (1−w)·fusion +
  w·CE): worse for w ≥ 0.3.
- Decoder / calibration / caps / one-parent variants on US/IN: ≤ +0.00015. Conservative logit shift on the unseen
  country helped a little (no-LLM India: −1.5 → 0.9273 vs 0.9120).
- Country-agnostic feature set (no country categorical, per-million frequency rates, région fill): US-held-out worse.
- Candidate shrink: top-15 full ∪ top-5 name = 17.9 candidates/S1 at 98.96% recall (proxy F0.5 −0.0010).
- Running now (do not duplicate): T1 = Qwen3.5 (xw-q35-pr) scores for the France-route tables (GPU1, ~17:25 IST);
  T4 = the US-only Qwen3.5 adapter continued on India pairs pseudo-labelled by two-teacher agreement + 100k US replay,
  gated on the other half of India with true labels (GPU0, gate ~17:10, then scoring ~45 min).

## 6. Resources and data
- This GPU machine: 2x RTX PRO 6000 Blackwell 96 GB (busy until ~17:25 / ~18:00), 64 cores, 122 GB RAM (shared with other
  users). Qwen3.5-4B LoRA ≈ 100 pairs/s training, ≈ 300–400 pairs/s scoring per GPU (MAXLEN 128). A US-only LightGBM
  LOCO fusion run takes ~15 min on 32 vCPU.
- AWS box: 16 vCPU, 123 GB RAM, 45 GB free, CPU only (all tables, runs, the F6 file).
- Local data under ~/amlc_ws:
  raw/dataset/train/{train_source1,2,3,train_ground_truth}.tsv, raw/dataset/test/test_source{1,2,3}.tsv,
  raw/synthetic_france/synthetic_france.tsv;
  blocks/norm/{s1,s2,s3,t1,t2,t3}.parquet (26 cols) and f2/norm_v2/ (France région fill);
  blocks/dense_ft/{train,test}_cands.parquet, blocks/dense_w50/{train,test}_cands.parquet (candidate lists);
  blocks/exp26/ce_loco/data/{train_cands_scored,pairs,gt,folds}.parquet (stock-e5 scored train candidates + labels);
  f2/f3/cands_w50_train_mx_ce_llm.parquet (80.4M rows) and f2/f3/cands_fr_test_mx_ce_llm.parquet (9,464,548 France
  rows): France-route tables with all features; f2/usin/train_cands_scored_llm.parquet (US/IN + Qwen3-4B feature);
  f2/data/{pairs,gt,folds,train_s1_ids,t1_france}.parquet;
  box/exp26/q35/Q_India/oof.parquet (India-proxy predictions: s1_id, cand_id, label, raw, cal, fold; India rows
  fold −1) and box/exp26/cotrain/feats_q35.feather (its feature table).
- Code + docs: /home/arush/workspace/workml/AMLC-2026-Arush (CONTEXT.md, docs/, code/business_entity_resolution/{src,scripts}).
- Model weights in the local HF cache (~/amlc_ws/hf): Qwen3.5-4B, Qwen3-4B, multilingual-e5-large, amlc-e5-ft, bge
  rerankers (base, v2-m3, fine-tuned copies), LoRA adapters listed in §3.
- Also for the India proxy: box/exp26/q35/cands_q35_US2India_scores.parquet (1,353,108 India-proxy pairs with the
  US-only Qwen3.5 logit `ce_logit`) and box/exp26/q35/loco_dense_India_oof.parquet (predictions of the no-LLM India-proxy
  fusion, same columns as oof.parquet).
- box/exp26/q35/cands_q35_US2India.parquet (1.68 GB): the stock-e5 scored candidates with the Qwen3.5 score merged in
  as sim_ce/sim_ce_rank/sim_ce_gap — the exact input table of the 0.96755 India-proxy run.
