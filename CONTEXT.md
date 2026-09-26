# AMLC 2026 — Business Entity Resolution: hand-off context

Written 2026-09-25 ~11:40 IST for a fresh session. Everything below is measured unless marked *estimate*. Times in IST (UTC+5:30). Challenge window ends **27 Sep 2026 23:59 IST**. Submissions: 5 per day. Model rule: MIT/Apache-2.0, ≤ 8B params.

## 00. ORGANISER RULE (relayed 25 Sep ~18:52 IST) — candidate set size counts in the final ranking
1. Blocking must scale (billions of records): no all-pairs comparison; candidate generation must cut to a small candidate set per S1.
2. Organisers review candidate_pairs.tsv AND the code that produces it alongside matching_results.tsv; **a smaller candidate set per S1 entity ranks higher**, beyond the public/private leaderboard.
Current dense route: ~37 candidates per S1 (64.3M test pairs). Anupam: top-20 within 0.15 cosine of the best (~15/S1). TODO before the final zip: recall-vs-size curve on held-out labels, shrink (e.g. cosine top-k + relative margin), retrain the matcher on the reduced set, candidate_pairs.tsv from the same run.

## 0. First principles (read this before anything else)

Business problem: Source 1 (S1) is a clean deduplicated list of businesses; Sources 2 and 3 are noisy vendor records (name, address, country only). For each S1 entity return the set of S2/S3 records that are the same business (0..11 of them). Scoring: **macro F0.5 per S1 entity** (precision weighted 2×; a singleton predicted empty scores 1.0, anything else 0.0). Test adds **France**, unseen in training.

Science problem: one-to-many record linkage from a deduplicated reference, with abstention, under a country shift. Four stages, each with its own metric:
1. **Candidate generation (blocking)** — recall ceiling; nothing not proposed can be matched.
2. **Pairwise scoring** — calibrated probability per (S1, vendor) pair.
3. **Set decoding** — per entity, choose the subset maximising *expected* F0.5 (empty set is a candidate); enforce **one parent per vendor record** (S1 is deduplicated, verified on all 7.6M training pairs).
4. **Generalisation** — leave-one-country-out as the France proxy.

Fixed evaluation protocol (never deviate; `docs/cv_protocol.md`): GroupKFold by S1 entity (5 folds, seed 2026, shared folds file), full vendor pool as distractors, out-of-fold isotonic calibration, expected-F0.5 decoder, one-parent rule, macro F0.5 over ALL held-out entities incl. singletons via `src/metric.py`; breakdown per country/source/match-count; LOCO for France.

## 1. Dataset facts (all measured; details in `docs/dataset_findings.md`, raw outputs `docs/eda_raw_output_*.txt`)

| | Train | Test |
|---|---|---|
| S1 | 2,206,821 (US 60%, India 40%) | 1,732,544 (India 47%, US 38%, **France 15%**) |
| S2 / S3 | 5,034,616 / 5,285,603 | 4,887,273 / 5,082,316 |

- Singletons 5.58%. Match count per entity: 1: 5.4%, 2: 17%, 3: 24%, 4: 22%, 5: 15%, 6+: 11%; mean 3.66.
- 26% of vendor records are **orphans** (match nothing). Every matched vendor record has exactly one S1 parent. Country always agrees within a pair. No id/row-order leakage. Data is synthetic from one generator (US/India distributions identical).
- Names are templated: 39% of S1 share an exact normalised name (“primary care group” ×253); only 109k distinct name tokens. Addresses are discriminative (5% shared). **No postal codes anywhere.**
- Name noise mix over all 7.6M pairs: identical-after-norm 26%, legal-suffix-only 23%, Indic script 7% (23% of S2 Indian names), domain-form (“duttainternationalschool.com”) 5.6%, complete rename 2.9%, former-name (“X f/k/a Y”) 1.5%, typos ~11%, word add/drop 12%. **14% of true pairs share no name token; 4% share no address token; 0% both** → candidate generation must union name-driven and address-driven retrieval.
- Address noise: empty 4.4%, components dropped 11%, street number differs in 10% (US) / 21% (India) of true pairs → number mismatch is a soft negative.
- France: 3 régions, 4 départements, 15 cities; 96% of S1 addresses have 3 comma parts; legal forms SARL/SAS/EURL/SA/SASU/SCI; vendors abbreviate street types (R., Av, Bd, Imp.) and give département instead of région. Accents (genuine and injected) all vanish under NFKD stripping. Structurally the easiest country; risk is only the absence of labels.

## 2. Pipeline as built (code: `code/business_entity_resolution/`, also on GitHub `Arush777/AMLC-2026-Arush` and HF `Arushhh/amlc-work/code`)

1. **Normalise** (`src/normalize.py`, `scripts/preprocess_normalize.py`): NFKD + strip accents, mojibake fix, junk tokens, legal-form extraction (3 countries), street types, US/India/France state & city canonicalisation, number extraction, transliteration of Indic tokens via a lexicon learned from training pairs (`artifacts/translit_name_lexicon.json`, 1,201 tokens, 96% test coverage). Output `norm/{s1,s2,s3,t1,t2,t3}.parquet` (S3 + HF).
2. **Candidates**, two routes (same schema: s1_id, cand_id, country, src, sim_*, f_*, rank_*):
   - **TF-IDF route** (`src/blocking.py`): char-3gram TF-IDF on spaceless name / name+address / address + word n-grams, sparse top-K (sparse_dot_topn), within country. Full test run took **6h20m** on the 16-vCPU box (India address passes are heavy). Test file: 86.5M pairs, 49.9/entity; forward-only filtered: 78.6M.
   - **Dense route** (`scripts/dense_retrieval.py`): multilingual-e5-large vectors (`emb/e5_full`, `emb/e5_name` on HF), GPU top-30 by full text + top-10 by name. Train: 79.7M pairs; test: 62.6M pairs; 36/entity.
3. **Pair scores** (`src/add_pair_scores.py`): e5 cosines (full, name) + BM25 word score (+normalised) per pair.
4. **Features** (`src/features.py`): 70 columns — rapidfuzz string sims on core/translit/spaceless names, IDF-weighted token overlap, address/number/city/state agreement (3-state), name & address frequency in S1, **competition margins** (entity-side and vendor-side: rank/gap to runner-up), source, country (open categorical), blocking sims.
5. **Fusion model** (`src/train_matcher.py`): LightGBM, 5-fold GroupKFold by S1, isotonic on OOF, decoder (`src/decode.py`, exact Poisson-binomial expected-F0.5), one-parent rule, `src/metric.py` scorer. Top feature: vendor-side competition margin (47% of gain).
6. **Predict** (`src/predict.py`): scores test pairs (use ONE fold model for speed: 5 models over 62.6M pairs takes hours on 8 cores), decodes, writes `matching_results.tsv` + `candidate_pairs.tsv`, runs the official validator.

## 3. Results so far (all held-out under the protocol)

| Measurement | Value |
|---|---|
| Blocking recall, TF-IDF route, forward-only, full pool (100k S1/country) | India **97.15%**, US **98.9%** pair recall; 46 cands/entity |
| Blocking recall, dense route, full pool, all 2.2M S1 | **97.05%** (India 96.2%, US 97.6%); 36 cands/entity |
| Zero-shot retrieval (142k pool, R@20): e5-large / bge-m3 / Qwen3-Emb-0.6B / Qwen3-Emb-4B | US .988/.982/.971/.983; India .973/.950/.912/.950 |
| Zero-shot decision macro F0.5 (single cosine + calibrate + decode, 142k pool): e5 / TF-IDF / BM25 / e5+TF-IDF avg | US .965/.964/.950/.977; India .945/.896/.865/.943 |
| **Fusion model, dense route** (300k held-out S1) | **macro F0.5 0.9750** (US .9767, India .9725), P .994, R .939, singletons 95.2%, AUC .99988 |
| Fusion model, TF-IDF route (200k held-out S1; vendor-side competition features dropped) | **0.9743**, AUC .99977 |
| Ablation, dense route, WITHOUT e5 cosines and BM25 (66 features; same 300k entities and folds as 0.9750; `/data/amlc/train_lgb_dense_ablation.log`, done 11:41 IST) | **0.97342** (US .9751, India .9708), AUC .99986 → e5+BM25 features are worth **+0.0016** |
| Dry run 3k India entities, strings+BM25 only, 2 folds | 0.953 (sanity only) |

**Submission 1 (uploaded 25 Sep ~11:15 IST):** dense-route model, one fold model, `output/dense_v1/matching_results.tsv` (MD5 bd4f374575156ca9d1644a0e060528f0), 1,732,544 rows, 5.53% empty, 3.28 matches/entity, France 841,909 / India 2,638,730 / US 2,194,756 selected pairs, validator PASS. Its `candidate_pairs.tsv` (829 MB, 62.6M ids) is beside it and must go in the final zip. Code zip: `amlc_code_dense_v1.zip`.


### 3a. Public leaderboard
- **Submission 1 (dense route, held-out 0.9750): public LB 0.965** (reported by the user 25 Sep ~14:05 IST). External reference files: friend 0.922, Chavhan 0.955.
- Gap −1.0 pt vs held-out is consistent with an unseen-country penalty: if US/India hold at ~0.974, France (15% of test S1) would be ≈0.91 — same as LOCO US→India 0.912 (inference, not measured). France calibration is the biggest lever.

### 3a-2. Fine-tuned route results (25 Sep 14:40–14:53 IST)
- CV on identical 300k clean S1 / folds / seed: **fine-tuned 0.98772** (US .9870, India .9887; P .9970, R .9669; singletons left empty 98.6%; candidate recall 99.49%) vs **stock-e5 0.97468** (P .9929, R .9381; 96.1%; 97.05%). Contamination check (`cmp/leak_check.py` on the box): entities with no candidate used as a fine-tune hard negative (18,757) gain +1.10 vs +1.32 for the rest; the channel via fine-tune S1 competitors could not be isolated (99.99% of entities exposed). Realistic gain +0.9 to +1.3 pts.
- Test file `output_dense_ft/matching_results.tsv` (MD5 13c09318…, validator PASS, 64.3M candidates). **France defect:** 7,199 France pairs (0.86%) link to a vendor naming another French city (submission 1: 421); 63 rows had >11 matches (60 France, up to 29, e.g. "Calais Distribution SASU" linked to 29 "... Distribution SASU" in other cities). The fine-tuned encoder never saw France.
- `scripts/postfix_ft_submission.py` → **`matching_results_ftfix.tsv`** (France cross-city pairs dropped, cap 11 by calibrated prob; 5,787,382 pairs; MD5 6c0bb06f…; PASS) and **`matching_results_hybrid.tsv`** (ftfix for US/India + submission 1 for France; 5,798,412 pairs; MD5 9c0b0c98…; PASS). Copies on Desktop: SUBMIT_FT_…, SUBMIT_HYBRID_…. Agreement of ftfix with submission 1: France 0.865, India 0.956, US 0.970 → France changed a lot; submitting both isolates France on the LB.

### 3a-3. Anupam's 0.982 file (25 Sep ~15:00 IST) — reference for France
- His approach (artifact claude.ai/artifact/Py3NevsQm2eaXeNdEtqZVy): fine-tuned e5-small retrieval (top-20 within 0.15 of best), ~50 features, US/India = LightGBM with cross-encoder t=0.45 (held-out 0.9891, P .996 R .973); **France = branch WITHOUT the cross-encoder, t=0.21**, chosen on a synthetic French check set (20k real France test S1 names/addresses → 68,934 noisy copies + 43,474 lookalikes of 5 types shaped on train lookalike stats; synthetic France F0.5 0.9755); caps 5 S2 / 6 S3 per S1.
- Agreement with his file reproduces known LB (friend .922/Chavhan .955/sub1 .965; linear fit residual ≤ .0015) → implied LB: FT raw .966, FT fixed .9665, **HYBRID .978**. By country vs his: FT US .989 / India .986 (sub1 .977/.967), **FT France .849 (sub1 .935)**.
- France gap is mainly retrieval: 71,257 France pairs in his file not in sub1, only 23,455 of them in our zero-shot candidates. Inferred France: his ≈ .94, ours ≈ .91.
- Rules: guidelines forbid "cheating, plagiarism, or unfair practices"; nothing on unlabelled test data. Combining with Anupam's outputs only if he is on the same team.

### 3a-4. French synthetic bench (25 Sep 15:30–15:55 IST; Anupam's synthetic_france, eval only)
- Bench: `hf_jobs/frsyn_bench_job.py` (HF, 2nd account) + box scripts in `scripts/external_compare/frsyn_*`. Anupam's metric (20k S1 incl. 1,112 empty = 1.0; true copy into another S1 weighs 12.97; calibrated lookalike weights). Protocol syn = synthetic pool only (his), mix = synthetic added to real France pool.
- Results (raw / calibrated): Anupam 0.9578 / 0.9755. Ours stock-e5 (submission-1 model): syn 0.9585 / 0.9777, mix 0.9541 / 0.9731. Fine-tuned: syn 0.9369 / 0.9587, mix 0.9123 / 0.9322 → never use the fine-tuned model for France.
- A France logit shift +1.5 looked better on the bench (syn 0.9632/0.9835, mix 0.9579/0.9780) BUT on real test it added 37,223 France pairs of which only 30% are in Anupam's file and a sample is mostly decoys (number changed, one word swapped, other street) → the generator's lookalikes do not match real decoys; the bench is fine for large differences, not for threshold tuning. V2 file (MD5 8e314507…) NOT to be submitted.
- Estimates: HYBRID ≈ 0.975–0.98 (sub1 0.965 + 0.85 × CV gain 0.9–1.3 pts; agreement map 0.978) — below Anupam's 0.982. Path to beat it: team ensemble with Anupam's model (his v2/v1n per-pair scores on his untouched REPORT half + on test).

### 3a-5. Encoder variants: WiSE-FT fixes France (25 Sep 16:02–16:15 IST, `hf_jobs/ckpt_diag_job.py`)
Full-text cosine only. US/India = embed_eval set R@20; France = Anupam synthetic set (record→S1 top-1 over 259k France S1; S1→record R@30; P(true copy > lookalike)).
| encoder | US R@20 | India R@20 | FR top-1 | FR R@30 | FR sep |
| stock zs | .9885 | .9725 | .9781 | .9744 | .9348 |
| WiSE 25% | .9977 | .9954 | .9844 | .9946 | .9731 |
| **WiSE 50%** | **.9995** | **.9989** | .9814 | **.9954** | **.9864** |
| halfway ckpt | .9988 | .9995 | .9050 | .9508 | .9698 |
| final ft | .9990 | .9995 | .8537 | .8833 | .9427 |
Fine-tuning collapsed French retrieval; weight averaging (0.5·stock + 0.5·final) keeps the US/India gain and beats stock on France. Full chain launched 16:13 IST on the 2nd HF account: 10 parallel encode jobs (`WISE_ALPHA=0.5`, `EMB_DIR=emb_w50`, `ONLY_VARIANT`), local orchestrator launches retrieval (`OUT_PREFIX=dense_w50`), box `scripts/pipeline_variant.sh` (P=dense_w50, MN=lgb_dense_w50, log /data/amlc/pipeline_w50.log).

### 3a-6. 50/50 blend pipeline and per-country files (25 Sep 17:05–17:45 IST)
- Blend LightGBM CV (same 300k/folds): **0.98551** (US .9849, India .9863; P .9954 R .9638; blocking recall .9949) vs fine-tuned 0.98772, stock 0.97468. Blend France on Anupam's bench: syn .9641/.9859, mix .9630/.9841 (raw/cal) — best France on the bench.
- XGBoost fusion ablation abandoned: ~6 s/round on the 16-vCPU box (≈4 h/model); code path works (`--learner xgb`).
- Real test: blend France adds 77,423 pairs vs submission 1; 52% also in Anupam's file. By house numbers: additions carrying all S1 numbers (45k, 72% in Anupam) or no number (7.6k, 78%) look true; numbers disagreeing (23k, **5%**) are number-shifted decoys.
- **Best of ours: `matching_results_ftUSIN_refFR.tsv`** (MD5 8ec414d6…, validator PASS with --check-ids): fine-tuned (fixed) US/India + refined France (submission-1 France + blend additions with agreeing/absent numbers; `scripts/external_compare/fr_refined.py`). Agreement with Anupam: ALL .9795, FR .9374, IN .9855, US .9886 → implied LB ≈ 0.979 (method underestimates files as good as his). Desktop copy SUBMIT_BEST_OURS_ftUSIN_refinedFR.tsv. Not confidently above 0.982 → cross-encoder route next.

### 3a-7. Cross-encoder route (25 Sep 17:49–18:17 IST) and HF hygiene
- bge-reranker-base fine-tuned 1 epoch on 1.18M pairs (S1 outside the 300k eval universe; positives + 4 hardest cosine negatives), job on 2nd account: val AUC 0.8823 → 0.9968 (25%) → 0.9974 → 0.9977 → **0.9979**, logloss 0.052. Model `Arushhh/amlc-ce` (private). Scored held-out 1.88M pairs + test 10.26M pairs (FT fusion p > 1e-3) → `ce/scores/`. Box `scripts/ce_pipeline.sh` (log /data/amlc/ce_pipeline.log): merge sim_ce/sim_ce_rank/sim_ce_gap → LightGBM `lgb_dense_ft_ce` → blend check → test → + refined France → validator → comparison.
- 18:17 IST: cancelled a forgotten cpu-xl job on the Arushhh account (6ab5aa52…, old TF-IDF train blocking `train_stage.sh`, running since 25 Sep 04:25 IST, no output since 10:33 IST, not used by the pipeline). Both HF accounts verified with no live jobs. Always check `HfApi().list_jobs(namespace=…)` on both accounts after a stage.

### 3a-8. Cross-encoder route RESULT (25 Sep 18:31 IST)
- LightGBM with CE features (`models/lgb_dense_ft_ce`), same 300k/folds: **0.98858** (US .9878, India .9897; P .9976 R .9680; singletons 98.9%; AUC .99978, logloss .00745) vs fine-tuned 0.98772, blend 0.98551, stock 0.97468; Anupam held-out 0.9891. sim_ce = 77.7% of gain. Post-hoc upweighting p=(1-w)fusion+w·CE: w=0/0.1 → .98858, w=.3 .98795, .5 .98524, .7 .97463 → not used.
- Test: `cmp/pf/matching_results_ce_USIN_refFR.tsv` (CE LightGBM US/India + refined France), MD5 1d08d3b1fb0cb768172dff8a30d3936b, validator PASS --check-ids, Desktop SUBMIT_CE_USIN_refinedFR_matching_results.tsv. Agreement with Anupam: ALL .9803 (best of ours), FR .9374, IN .9866, US .9894. CE model on France directly (ce_raw) is bad (FR agreement .8639, 1,566 cross-city) → France stays refined.
- Leaderboard context (user, 18:35 IST): #1 = 0.98695; team rank 21 with Anupam's 0.98186.

### 3a-9. France v2 (French-aware cross-encoder) — REJECTED; submission of 25 Sep night (19:41 IST)
- CE v2 = CE v1 warm start, lr 1e-5, 1 epoch on 700k original + 709k Frenchified US train pairs (`scripts/external_compare/frenchify.py`, train-only, label-blind). Val: original AUC .99791→.99798 (no loss), Frenchified .98472→.99565. French bench, CE alone (true copy vs lookalike): v1 .9348 → v2 .9746. Blend+CE v2 LightGBM (`lgb_dense_w50_ce2`) CV US/India .98711; French bench (mix, Anupam metric) raw .9663 / cal .9864 (best on bench).
- REAL TEST says no: France v2 vs refined France, using P(true | address×name pattern) measured on labelled TRAIN pairs (`pattern_rates.py`, `pattern_apply.py`): v2 adds 37,780 pairs (≈41% true) and drops 23,742 (≈68% true, incl. 11,603 "same street+number, one word swapped" which are 98% true in train) → ≈ −500 TP, +14,600 FP. House-number-conflict pairs 3.25% vs 1.11%. The synthetic bench misleads (its lookalikes ≠ real decoys) — use it only for coarse screening.
- Refined France vs Anupam's France (same method): refined-only 51,910 pairs ≈73% true (~37.7k), Anupam-only 32,989 ≈43% true (~14.2k) → ours better on France. Sonnet judges (AUC .874 on known answers) disagreed because they treat same-address word swaps as decoys (instruction bias).
- Key train pattern rates: same st+no & identical name .997; one word swapped .980; one word added .933; no shared word (rename/initials) .782; same street other number & identical .54, swap .50, word added .077; other address identical .146.
- **Submitted tonight (user): `matching_results_ce_USIN_refFR.tsv`**, MD5 1d08d3b1fb0cb768172dff8a30d3936b (Desktop SUBMIT_CE_USIN_refinedFR_matching_results.tsv).
- **LB result: 0.9812** (team best stays Anupam's 0.98186; gap −0.0007). Pre-submit estimate was 0.980–0.984. The "our France beats Anupam's" claim from pattern rates is NOT confirmed by LB. Next: paired probe (our US/IN + Anupam FR) to split the gap by country; macro-F0.5 is a per-S1 mean, so country contributions add exactly.

### 3a-10. Fable reviewer findings (25 Sep 20:20–21:05 IST; outputs /data/amlc/fable*/, loco_shift/, indic_check*)
- France root cause (measured): mis-ranking not calibration (LOCO oracle calibration India .912→.928, US .9607→.9616); French vendors carry région 32% / département 32% / none 36% instead of a state → `a_state3` −0.06 on top French pairs vs .997 US; France crowded (43.5 S1/street vs 17.5; 4.2 same-address unrelated-name pairs per S1 vs 0.57); parsing fine (numbers 93%). Our France over-predicts (empty 4.65% vs 5.5% Anupam, 5.6% train).
- LOCO logit-shift sweep (`/data/amlc/loco_shift/sweep.log`): India-held-out 0 → .9120, −0.5 → .9190, −1.0 → .9235, −1.5 → .9273, +0.5 → .9038; US-held-out .9607 / .9620 / .9614 / .9587 / .9578 → conservative shift helps on an unseen country.
- US/IN (measured on OOF): 79% of FN pairs are empty-address vendors whose name is shared by several S1 (calibrated ≈1/k, irreducible); decoder/calibration/caps/one-parent variants ≤ +0.00015. Test US/IN distributions match OOF → LB gap is France. Implied France (inferred): ours ≈.938, Anupam ≈.941.
- Blocking (measured, train): full top-15 ∪ name top-5 = 17.9 cands/S1, recall 98.96% (proxy F0.5 −0.0010); + exact key city|number|street → 18.8/S1, 99.17% (−0.0006). Anupam-style cosine margin 0.15 → 92.3% recall with our model: do not port.
- Code audit: decoder, metric, folds, calibration, output path verified correct. US frequency features are absolute counts (test US tables half size → −0.0005; fix: per-million rates). Audit claim "fine-tuned retrieval misses Indic test-only vocabulary, +0.003–0.007" is WRONG: those words occur in train and the 19,286 train vendors containing them have a true parent 0.0% of the time (decoys); Anupam's file assigns none of the 36,379 test ones either.
- Probe file built (not planned for submission; user rule: no diagnostic/heuristic submissions): Desktop PROBE_26SEP_anupamUSIN_ourFR.tsv, MD5 62461a2d….

### 3a-11. Domain-generalisation validation runs (25 Sep 21:25–22:27 IST; `scripts/dg_runs.sh`, log /data/amlc/dg_runs.log)
| Run | Setting | Result |
|---|---|---|
| dg_ft_ce | US/IN ft+CE cands, AMLC_FREQ_RATE=1, norm_v2 | CV **0.98859** (was 0.98858): neutral on CV; fixes measured test-size count shift (audit ≈ −0.0005 US) |
| w50old_loco_{India,US} | 50/50 e5 cands, old features | India-held-out 0.97711, US-held-out 0.97854 |
| dg_w50_loco_{India,US} | + norm_v2 + rates + drop country,a_district3,x_s1name_paddr,x_pname_s1addr,p_translit_unknown | 0.97754 / **0.97617** → US side worse: FAILS the both-directions gate |
| dg_w50 | same, in-country | CV 0.98535 (old 0.98551) |
- Caveat: the w50 encoder was fine-tuned on US+India, so w50 LOCO is not a clean unseen-country test. Only stock-candidate LOCO (0.9120 / 0.9607) is clean.
- norm_v2 (`scripts/region_fill.py`): French vendors missing a region 68% → 3%. US/IN unchanged. Cannot be validated without French labels.
- 26 Sep 06:35 IST: a second session ("Amazon ML Challenge 2026 score improvement") started box jobs in /data/amlc/exp26 (LOCO ablations on stock cands, fr_diag). Coordinate before launching box work.

### 3b. Leave-one-country-out (measured 25 Sep 11:35 IST, dense-route model, same features/folds)
| Trained on | Scored on (held-out country) | Macro F0.5 | Decoder expected | Gap |
|---|---|---|---|---|
| US only | India (120,228 entities) | **0.9120** | 0.963 | over-confident by 5 pts |
| India only | US (179,772 entities) | **0.9607** | 0.971 | over-confident by 1 pt |
Within-country reference: 0.9750. **Implication for France:** an unseen country costs 1.4 to 6.3 points, mainly because calibration does not transfer (the model over-predicts on the unseen country, hurting precision). Mitigations to test next, in order: (1) retrain without the `country` categorical and any country-scaled frequency features (country-agnostic model) and re-run LOCO; (2) a more conservative decode on unseen-country entities (higher `--min-prob`, or shrink calibrated probabilities toward the prior); (3) pseudo-label calibration on the France test slice (high-confidence pairs only). Logs: `/data/amlc/train_loco_dense_{India,US}.log`, models in `s3://amlc-2026-478982785786/models/loco_dense_*`.

### 3b-2. Findings 25 Sep 12:00–12:15 IST (takeover session)
- **Orphans are designed decoys** (25 random train orphans vs their nearest S1): near-duplicate name, house number shifted by a few (4836 vs 4823, 7014 vs 7012, A-65 vs A-63) and usually an added word (Trading, Holdings, Partners, Enterprises; France: "France"). True pairs also have number noise (US 10%, India 21%) but mostly typos, truncation (4290→429), zero-padding, prefix changes.
- **Test has more vendors per S1** than train: 5.53 (France), 5.82 (India), 5.76 (US) vs 4.68 in train; both our submission and an external comparison file assign only 56–61% of test vendors (train: 74% of vendors have a parent) → likely a higher orphan/decoy share in test; the leaderboard may land below the held-out 0.975.
- **Comparison with an external submission file** (user's friend; not in repo): 5,306,145 pairs common, 369,250 only ours, 495,589 only theirs; identical sets for 63.1% of entities (US 72.0%, India 61.2%, France 46.2%). Blind hand review of 120 disagreeing pairs: ours-only 41 correct / 8 wrong / 11 unsure; theirs-only 23 / 30 / 7. Of theirs-only pairs, 93,871 (France 34,127 = 41% of their France extras) are **absent from our 62.6M candidates**, and those were 15/16 correct in the sample (domain forms, complete renames at the same address, Indic script). → our decisions are better where both saw the pair; **our dense top-30/top-10 retrieval misses rename/domain/Indic matches, worst in France** (15 cities, crowded neighbourhoods). Evidence for plan step 3 (candidate union with address-driven retrieval).
- Pair probabilities for submission 1 regenerated (same model/cands) with `--save-probs` → `/data/amlc/output_dense_1fold_probs/pair_probs.parquet` (log `predict_1fold_probs.log`).
- **Handover:** the old chat's fine-tune agent was stopped at 12:02 IST; this session alone launches HF jobs now.

### 3c-2. Fine-tune chain progress (takeover session, 25 Sep)
- Fine-tune job 6ab609496b030d633f690634 COMPLETED 12:34 IST; val loss 2.4727 → 0.00767 (25%) → 0.00557 → 0.00445 → **0.00392**; final = `Arushhh/amlc-e5-ft` commit af8ae184cce6e6cad37d8ad5ef53d158c9c84b96 (branch `final`).
- Eval job 6ab61e7952d0dbd7f1d8ea3c (a100) COMPLETED 12:46 IST, results `eval/results_ft/`. **Gate passed.** R@20 US 0.9883→**0.9990**, India 0.9725→**0.9995** (India empty-address 0.435→1.000, rename 0.973→0.999). Single-cosine macro F0.5 US 0.9595→**0.9629**, India 0.9378→**0.9678**; e5ft+tfidf ensemble US 0.9846, India 0.9802. (This run's zero-shot F0.5 is lower than the older reference .965/.945 — config differs; same-run comparison is the valid one.)
- Launch failures fixed: L4 container fault (HF side); `hf` CLI used before install in ft_launch_step34.sh; private model not loaded without token in eval (pre-download with token now, same in encode_e5_ft.py). Launch job loops in bash, not zsh (zsh does not word-split `set -- $spec`).
- Encode jobs (a100-large, 12:51 IST): A = 6ab621086b030d633f690890 (s1,s2,s3), B = 6ab621086b030d633f690892 (t1,t2,t3) → `emb_ft/`.
- dense_ft_retrieval.sh now takes SPLITS=train|test. Encode B done 14:02 IST (all 6 test arrays verified). Retrieval runs on the SECOND HF account (HF_TOKEN_2 = user anupamrawatIITB; Arushhh had $9.41 left at 13:45) via `hf_jobs/launch_retrieval.py` (job secret = Arushhh token for repo writes): test job 6ab631c46b030d633f690a86 launched 14:03; train job launched automatically when encode A completes.
- Stock-e5 baseline on the clean universe (`--exclude-s1 ft/out/train_s1_ids.parquet`, all S1 kept as competitors): **0.97468** (US .9764, India .9720), 300k S1, singletons 8.6% (vs 5.6% in the 0.9750 sample, because fine-tune S1 all had matches) — the number the fine-tuned model must beat on identical entities. Box pipeline `scripts/pipeline_ft_compare2.sh` (log /data/amlc/pipeline_ft_compare2.log) waits for dense_ft train → trains lgb_dense_ft → waits for test → predicts → output_dense_ft/.

### 3c. e5 fine-tune status at hand-off
Triplets prepared and uploaded (`ft/train_triplets.parquet`, `ft/train_s1_ids.parquet` = S1 ids used for fine-tuning; **exclude these ids from fusion-model evaluation folds when fine-tuned cosines are used**). HF job `6ab609496b030d633f690634` (a100-large) running since ~11:10 IST. The GPU agent that owns the chain reports into the OLD chat session; the new session should instead check `hf jobs inspect 6ab609496b030d633f690634`, the model repo `Arushhh/amlc-e5-ft`, and `emb_ft/` files on `Arushhh/amlc-work`.

Pending/unknown: public leaderboard score (compare with 0.975); fine-tuned e5 results. (LOCO and the ablation are done: sections 3, 3b.)

## 4. Jobs running at hand-off (check these first)

| Job | Where | Log / output | Expected |
|---|---|---|---|
| DONE by 11:41 IST: BM25-score dense train cands → LOCO India → LOCO US → ablation (no e5/BM25). Box now runs only `pipeline_ft_compare.sh` (polling the Hub) | AWS on-demand box, nohup chain | `/data/amlc/score_dense_train.log`, `/data/amlc/train_loco_dense_{India,US}.log`, `/data/amlc/train_lgb_dense_ablation.log`; models synced to `s3://amlc-2026-478982785786/models/` | LOCO ~12:15–13:00, ablation ~13:30 |
| e5 contrastive fine-tune chain (agent) | prep on the on-demand box → HF a100-large fine-tune → eval → re-encode (2× a100) | HF repo `Arushhh/amlc-work` paths `ft/`, `emb_ft/`; model repo `Arushhh/amlc-e5-ft`; `hf jobs inspect <id>` | fine-tune done ~12:20, eval ~12:45, re-encode ~13:25 |
| TF-IDF-route scored test pairs | on box `/data/amlc/blocking/test_cands_scored.parquet` (2.76 GB) + model `models/lgb_v2_1fold` | ready; prediction NOT run (user declined; ~30 min if wanted) | — |

## 5. Next steps (the plan; do not add detours)

**User decision 25 Sep ~16:45 IST:** if neither the 50/50-blend LightGBM nor the XGBoost fusion is expected to beat Anupam's 0.982, next = train our own cross-encoder (hard pairs from training S1 only, never the held-out 300k / exclude-s1 set), add cross-encoder score + bi-encoder cosines as fusion features, and upweight the cross-encoder (e.g. final p = w·p_CE + (1−w)·p_fusion, w chosen on held-out). Anupam's trained cross-encoder was also requested (weights, input format, ce_seen_s1 / s1_split) for a combination.


1. When `emb_ft/` (12 arrays) exists and the fine-tuned model beats zero-shot on the eval: run `scripts/dense_retrieval.py` with the new vectors (HF a100 job; the L4 is gone) for train and test; report recall.
2. `add_pair_scores --bm25` on both; retrain fusion (5-fold) → compare with 0.9750; predict test with one fold model; validator; **submission 2**.
3. Candidate union (dense ∪ TF-IDF forward-only) → retrain → the recall ceiling (97%) is the largest remaining loss.
4. Cross-encoder (bge-reranker-v2-m3, Apache) fine-tuned on hard candidate pairs; score only 0.2<p<0.8 test pairs; add as a column; retrain.
5. LOCO readout → if France proxy is weak, drop country-specific features.
6. Methodology doc (`student_resource/Documentation_template.md`), final zip: `output/{matching_results.tsv,candidate_pairs.tsv}` from the SAME run + `code/business_entity_resolution/{src,README.md,requirements.txt}` + the doc.

## 6. Infrastructure — how to operate it

### AWS (account 478982785786, us-east-1; operator card: https://claude.ai/code/artifact/d19dabd9-f62e-4b95-bc2b-4f4bfbd497b7)
- **Only machine left:** `ssh -i ~/.ssh/id_ed25519 ubuntu@98.81.204.199` — r7i.4xlarge ON-DEMAND (16 vCPU = 8 physical cores, 123 GB RAM, ~$1.06/h, cannot be reclaimed). Python: `/data/venv/bin/python` (NOT /opt/pp). Data root `/data/amlc`: `raw/`, `parquet/` (tables + gt/pairs), `norm/`, `hub/emb/` (all 12 e5 arrays), `dense/`, `blocking/`, `models/`, `output_*`, `code/` (rsync of the repo). `aws` CLI works via instance role (no keys) for **S3 `s3://amlc-2026-478982785786`** (raw, parquet, norm, artifacts, blocking, blocking_study, dense, models, output_*). Sync stage outputs to S3 immediately.
- Spot: **five reclaims in one night** (CPU workers lived 20–74 min; the L4 GPU box lived 12.5 h and is gone). Do not plan >20-minute uninterruptible work on spot. The "AWS MLC setup steps" Claude session (peer on this Mac) operates the console via CloudShell; message it for launches/terminations; it will not relaunch spot without explicit instruction.
- Traps learned: (1) `pgrep -f "src.blocking"` matches the **tmux server** whose argv contains the launch command — check `ps -o cmd` before signalling; a SIGSTOP on it freezes every tmux command. (2) `pkill -f <pattern>` with the literal pattern in your own ssh command kills your own shell — use `[s]rc.predict` style and never put the literal string in the same command as its launch. (3) SSH to the box stalls while it is CPU-saturated; use short commands, run long ones under `setsid nohup ... &` or tmux with logs, and read logs, never the tmux server. (4) parquet outputs of `blocking.py` are valid only when the run completes.

### Hugging Face (user `Arushhh`; token `HF_TOKEN` in `/Users/ashoksharma/AMLC_2026/.env`; guide `USING_HF_GPUS.md`)
- Load token without printing: `set -a && . /Users/ashoksharma/AMLC_2026/.env && set +a`. Never write it to a file or the remote; for uploads from the box use `code/scripts/hub_upload.py` with the token on stdin.
- **Repos:** dataset `Arushhh/amlc-work` (PUBLIC, ~120 GB: `code/`, `norm/`, `emb/e5_full|e5_name/{table}.npy + _ids.parquet`, `ft/`, `emb_ft/`), model `Arushhh/amlc-e5-ft` (fine-tuned e5). Challenge data mirror `Anupam-Rawat-IITB/data_` (public).
- **Jobs:** `hf jobs run --flavor a100-large --timeout 240m --secrets HF_TOKEN -d <image> bash -lc '<cmd>'` (timeout single unit; verify `hf jobs inspect <id>` command starts with ["bash","-lc"]). Read logs of running jobs with `curl -s -N --max-time 20 -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/jobs/Arushhh/<id>/logs` (data: JSON lines); `hf jobs logs` and `hf jobs ps` misbehave from non-TTY. Disk is ephemeral: upload outputs during the job. `cpu-xl` (64 vCPU) was **slower than 8 real cores** for sparse blocking — don't use it for that. a100-large: e5-large encodes ~4,650 rec/s (full text, max_seq 80), ~8,400 rec/s (name, 32).
- **Billing:** by actual job runtime only; nothing is billed when no job runs (`hf jobs inspect` shows RUNNING/COMPLETED). Spent so far: **$6.18** on GPU (3 encode jobs) + unpriced `cpu-xl` runs (~8 h; rate unlisted — read it off https://huggingface.co/settings/billing). Started at $34.35. Keep a $5 reserve; the fine-tune chain is budgeted ≤ $12.
- Job scripts: `code/hf_jobs/encode_e5.py` (encoding), `hf_jobs/train_stage.sh`, `hf_jobs/test_block.sh` (CPU stages; slow flavour), evaluation scripts `code/scripts/embed_eval.py`, `embed_f05.py`, `bm25_eval.py` (eval set + vector caches in `s3://…/ckpt/embed_eval/`).

### GitHub
- Repo `https://github.com/Arush777/AMLC-2026-Arush` (token `GITHUB_TOKEN` in `.env`; push with a transient credential helper, never write the token into `.git/config`). Push: `code/`, `docs/`, `CONTEXT.md`, README/requirements, scripts. Never push: `.env`, dataset TSVs, parquet/npy/duckdb, submission TSVs (`.gitignore` covers these). Commit messages end with a `Co-Authored-By:` line naming the model that wrote the commit.

### Laptop
8 GB M2. Never load the TSVs in pandas; DuckDB copy of all tables lives in the session scratchpad (`amlc.duckdb`). The official validator on the 829 MB candidate file swaps the laptop; run `--matching` only locally, full check on the box.

## 7. Standing rules from the user
- Follow the plan; no side experiments without asking. When spot dies, move GPU work to HF immediately. Always give ETAs in IST. Watch the HF balance. Report only numbers traceable to a log line; flag doubts immediately.

## 8. Key files
`docs/problem_analysis.md`, `docs/dataset_findings.md`, `docs/cv_protocol.md`, `docs/embed_eval_results.txt`, `docs/embed_f05_results.csv`, `docs/eda_raw_output_1..6*.txt`, `code/business_entity_resolution/README.md` (reproduction commands), explainer page https://claude.ai/artifact/GjMuvQYQMWyRgU2oKTAvzM.

## 9. TAKEOVER RUNBOOK for the e5 fine-tune chain (the agent driving it lives in the OLD chat; if that chat is closed, drive these steps by hand)

State at 11:55 IST 25 Sep: fine-tune job `6ab609496b030d633f690634` (a100-large) RUNNING, ~45% done, training ETA 12:33 IST; halfway checkpoint already pushed to model repo `Arushhh/amlc-e5-ft`. Triplets: `Arushhh/amlc-work/ft/train_triplets.parquet` (1.5M), fine-tune S1 ids `ft/train_s1_ids.parquet`. Agent writes progress to `Arushhh/amlc-work/ft/STATUS.md` after each step — read it first. All scripts are in `code/hf_jobs/` locally and on the Hub under `code/hf_jobs/`.

Always: `set -a && . /Users/ashoksharma/AMLC_2026/.env && set +a` first (HF_TOKEN). Check a job: `hf jobs inspect <id>`; read its log: `curl -s -N --max-time 20 -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/jobs/Arushhh/<id>/logs`.

**Step A — wait for the fine-tune to finish** (`hf jobs inspect 6ab609496b030d633f690634` → COMPLETED; model repo gets branch `final` and `ft/train_log.json` appears). If it fails, relaunch `hf_jobs/train_e5_ft.py` (read its docstring for env vars) on a100-large, timeout 180m.

**Step B — evaluate fine-tuned vs zero-shot** (decides whether to continue). Job on l4x1 or a100-large, timeout 90m:
`hf jobs run --flavor a100-large --timeout 90m --secrets HF_TOKEN -e FT_MODEL=Arushhh/amlc-e5-ft -d pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime bash -lc 'pip install -q huggingface_hub 2>&1|tail -1; python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(\"Arushhh/amlc-work\", repo_type=\"dataset\", local_dir=\"/workspace/boot\", allow_patterns=[\"code/hf_jobs/eval_ft_job.sh\"], token=os.environ[\"HF_TOKEN\"])"; bash /workspace/boot/code/hf_jobs/eval_ft_job.sh'`
Needs `eval/` on the Hub (eval set + zero-shot cache + singletons); the agent prepared it (check `eval/` files exist; if not, they are in `s3://amlc-2026-478982785786/ckpt/embed_eval/` — copy from the box with `code/scripts/hub_upload.py`). Results land in `eval/results_ft/`. Continue only if the fine-tuned model is >= zero-shot on India recall@20 and macro F0.5 (zero-shot: R@20 US .988 / India .973; macro F0.5 US .965 / India .945).

**Step C — re-encode 24M records with the fine-tuned model**, two jobs in parallel (a100-large, timeout 240m):
`hf jobs run --flavor a100-large --timeout 240m --secrets HF_TOKEN -e MODEL=Arushhh/amlc-e5-ft -e EMB_DIR=emb_ft -e TABLES=s1,s2,s3 -e JOB_TAG=A -d pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime bash -lc 'pip install -q huggingface_hub 2>&1|tail -1; python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(\"Arushhh/amlc-work\", repo_type=\"dataset\", local_dir=\"/workspace/boot\", allow_patterns=[\"code/hf_jobs/encode_e5_ft.py\"], token=os.environ[\"HF_TOKEN\"])"; pip install -q "sentence-transformers==4.1.0" "transformers==4.51.3" "huggingface_hub==0.36.1" pyarrow 2>&1|tail -1; python /workspace/boot/code/hf_jobs/encode_e5_ft.py'`
and the same with `-e TABLES=t1,t2,t3 -e JOB_TAG=B`. Expect ~70 min each, ~$3 each. Verify 12 arrays under `emb_ft/e5_full/` and `emb_ft/e5_name/` on the Hub.

**Step D — dense candidates from the fine-tuned vectors** (a100-large, timeout 240m; script already on the Hub):
`hf jobs run --flavor a100-large --timeout 240m --secrets HF_TOKEN -d pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime bash -lc 'pip install -q huggingface_hub 2>&1|tail -1; python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(\"Arushhh/amlc-work\", repo_type=\"dataset\", local_dir=\"/workspace/boot\", allow_patterns=[\"code/hf_jobs/dense_ft_retrieval.sh\"], token=os.environ[\"HF_TOKEN\"])"; bash /workspace/boot/code/hf_jobs/dense_ft_retrieval.sh'`
Outputs `dense_ft/train_cands.parquet`, `dense_ft/test_cands.parquet`, `dense_ft/train_cands_metrics.json` (train recall; compare with zero-shot 97.05%).

**Step E — automatic on the AWS box.** `scripts/pipeline_ft_compare.sh` is already running under nohup on 98.81.204.199 (log `/data/amlc/pipeline_ft_compare.log`), polling the Hub every 2 min for `dense_ft/*`. It then: filters train candidates to S1 ids NOT in `ft/train_s1_ids.parquet` (no leakage), BM25-scores, trains `lgb_dense_ft` and the zero-shot baseline `lgb_dense_zs_clean` on the same entities/folds (`--max-s1 300000 --eval-universe cands`), prints both HEADLINE macro-F0.5 lines (the comparison against 0.9750), scores test with one fold model, validates, uploads `output_dense_ft/` to S3. If the box process died (`pgrep -f pipeline_ft_compare`), relaunch: `cd /data/amlc && setsid nohup bash -c "W=16 bash /data/amlc/code/scripts/pipeline_ft_compare.sh > /data/amlc/pipeline_ft_compare.log 2>&1" &`.

**Also running/queued on the box:** ablation without e5/BM25 (`/data/amlc/train_lgb_dense_ablation.log`, after the LOCO runs); results sync to `s3://amlc-2026-478982785786/models/`.

**Submission status:** submission 1 uploaded twice on 25 Sep (first attempt failed at the portal for an unknown reason with a file that passes every published check incl. `--check-ids`; the exact file is `output/dense_v1/matching_results.tsv`, MD5 bd4f374575156ca9d1644a0e060528f0; a copy `~/Desktop/SUBMIT_THIS_matching_results.tsv`). If the portal fails again, get the portal's error text before changing anything.
