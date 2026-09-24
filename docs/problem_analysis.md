# AMLC 2026 — Business Entity Resolution: Problem Analysis

Date: 2026-09-25. Status: pre-data. Every item marked **[verify]** must be checked against the training data the moment it lands.

## 1. The business problem in one paragraph

Amazon holds a clean, deduplicated list of businesses (Source 1). Two data vendors (S2, S3) send records about businesses, described only by name, address and country, each with its own formatting habits. The goal is to attach every vendor record to the S1 business it describes so that S1 can be enriched. Attaching a vendor record to the wrong business corrupts that business's profile, which is worse than leaving it un-enriched. That cost asymmetry is why the metric is F0.5.

## 2. The science problem

**One-to-many record linkage from a deduplicated reference, with abstention, optimised for per-entity F0.5, under a country shift.**

Decompose into four sub-problems, each with its own local metric:

| Stage | Science problem | Local metric |
|---|---|---|
| A. Candidate generation (blocking) | Approximate nearest-neighbour retrieval under string-similarity kernels | Pair recall vs. ground truth; reduction ratio |
| B. Pairwise matching | Supervised binary classification of (S1, S2/S3) pairs with **calibrated** probabilities | Pairwise log-loss, AUC-PR, precision at high recall |
| C. Set decoding | Per-S1-entity subset selection maximising **expected** F0.5, subject to each S2/S3 record having at most one S1 parent | Macro F0.5 (the leaderboard metric) |
| D. Domain generalisation | Transfer to an unseen country (France) with no labels | Leave-one-country-out macro F0.5 |

Most teams will build A and B and apply a global threshold. Stages C and D are where the differentiation is.

### Structural facts that shape everything

1. **S1 is deduplicated, so every S2/S3 record has at most one S1 parent.** This turns independent pairwise decisions into a constrained assignment. If a vendor record scores well against two S1 entities, at most one is right; the margin between them is evidence, and when the margin is small the precision-optimal move is to assign it to neither. [verify: no S2/S3 id appears under two S1 ids in the ground truth]
2. **S2/S3 are not deduplicated.** One S1 entity can match several S2 records (the PDF example: S1-00001 → S2-00047, S2-00193, S3-00812). Vendor records of the same business are near-duplicates of each other. That is exploitable as corroborating evidence (collective ER) but also propagates errors.
3. **Orphans may exist.** S2/S3 records whose business is not in S1 at all. The fraction of S2/S3 ids that never appear in the ground truth decides the whole decoding strategy. [verify: ground-truth coverage of S2 and S3 ids] Coverage near 100% means a near-pure assignment problem where mutual-best-match is powerful. Coverage well below 100% means abstention is essential and orphans are the main source of false merges.
4. **Singletons.** S1 entities with no matches score 1.0 for an empty prediction and 0.0 for anything else. Their share of S1 sets a floor on how conservative to be. [verify: singleton rate overall and per country]
5. **Macro averaging means every S1 entity weighs the same.** An entity with 6 matches and one with 1 match count equally. A partial answer on a many-match entity still scores well (1 of 3 correct gives 0.71) while a 1-match entity is binary. The leaderboard is therefore dominated by the binary cases: singletons and one-match entities. [verify: match-count distribution]
6. **The test is transductive.** Test S1/S2/S3 are all given and the test universe is closed. Every unsupervised signal (token IDF, within-source duplicates, name and address frequency, pseudo-labels) can be computed on test itself. Only labels are missing.
7. **France appears only in test.** A guaranteed covariate shift on an unknown fraction of test entities. Pipelines that depend on English or Hindi-transliteration dictionaries will degrade; character-level similarity and multilingual encoders will not.

## 3. Reading the metric precisely

Per S1 entity, with prediction set S and truth set T:

- T empty, S empty → 1
- T empty, S non-empty → 0
- T non-empty, S empty → 0
- otherwise P = |S∩T|/|S|, R = |S∩T|/|T|, F = 1.25·P·R / (0.25·P + R), and 0 if |S∩T| = 0

Consequences:

- One correct out of k true: F = 1.25/(0.25k + 1). k=1 → 1.00, k=2 → 0.83, k=3 → 0.71, k=4 → 0.63. Under-predicting is cheap.
- One wrong alongside one right (k=1): P=0.5, R=1 → 0.56. Over-predicting is expensive.
- Anything at all on a singleton → 0. That is the most expensive mistake per entity.

**Decoding rule (Stage C).** Given calibrated candidate probabilities p_1..p_m for an entity, the expected F0.5 of any subset can be computed exactly with a Poisson-binomial dynamic programme (candidate sets are small). The empty set has expected value ∏(1−p_i). Choose the top-k subset (k = 0..m) with the highest expected F. Rough thresholds under independence: a lone candidate is worth including at p > 0.5; a second candidate, when the first is at 0.95, needs p > ~0.69; a third needs more. The right threshold is context-dependent, so a global cutoff is provably sub-optimal for this metric. This is standard F-measure-optimal prediction (Jansche 2007; Nan et al. 2012) and costs nothing at inference.

Calibration matters more than ranking quality here. Use isotonic or Platt scaling on held-out predictions and check it per country and per source.

## 4. Expected noise and what handles it

| Noise (from PDF and video) | Handled by |
|---|---|
| Legal suffixes and abbreviations (Inc, Corp, Pvt, Ltd, SARL, SAS) | Normalisation map plus IDF down-weighting; these tokens are frequent so IDF makes them nearly free; GBDT learns the rest |
| & vs and, punctuation, case, diacritics | Unicode NFKD, strip diacritics, lowercase, punctuation to space; char n-grams |
| Typos, transliteration variants (Shri / Sri / Shree) | Char 2–4-gram TF-IDF cosine, Jaro-Winkler, Damerau-Levenshtein, Double Metaphone |
| Word-order transpositions, DBA and trade names | Token-set ratio, token-sort ratio, bag-of-tokens Jaccard; cross-encoder |
| Address abbreviations (Rd / Road, St / Street, Rue / R., Bd) | Normalisation map; char n-grams tolerate the remainder |
| Missing components (no PIN, no state), landmark references | Three-state numeric features (match / mismatch / missing) that never penalise absence; IDF-weighted overlap so "Near SBI ATM" adds little |
| Component reordering, municipal numbering | Token-set features; number-token multiset overlap |
| French elision (L'Épicerie / L Epicerie / Lepicerie) | Char n-grams; strip apostrophes before tokenising |

The single most robust signal in this family is **IDF-weighted overlap of rare tokens**. Two records sharing "Robotics" and a rare surname are almost surely the same business; sharing "Restaurant" and "Road" means nothing. Character n-gram TF-IDF cosine on the normalised name captures most of this for free and is language-agnostic.

## 5. Hard negatives: where false merges come from

1. **Chains and franchises.** Same name, different branch. Address must decide. Feature: how many S1 entities share this normalised name within the country. High count → require address agreement (street number or postal code), else abstain.
2. **Shared address, different business.** Malls, complexes, coworking, "Near SBI ATM, MG Road". Feature: how many S1 entities share this normalised address. High count → require strong name agreement.
3. **Sibling entities.** "ACME Robotics Pvt Ltd" vs "ACME Robotics Services" at the same address. Genuinely ambiguous; learn what the ground-truth generator considers a match.
4. **S1 near-twins.** If S1 is not perfectly deduplicated, vendor records split arbitrarily between twins. Feature: S1-side ambiguity (does this S1 entity have a near-identical S1 neighbour). If yes, abstain unless evidence is decisive. [verify: S1 self-similarity]
5. **Orphans that resemble something.** A vendor record for a business absent from S1 that happens to look like one present. Only calibration and abstention handle this.

Competition features address 1–4 directly. For each candidate pair include: the candidate's rank among the S1 entity's candidates, its score gap to the best, the number of candidates above a threshold, and symmetrically from the vendor record's side (how many S1 entities it scores highly against, and the margin). These turn "is this pair similar?" into "is this pair the uniquely best explanation?", which is what precision needs.

## 6. Proposed pipeline (efficient, robust, to the point)

**Normalisation** (shared by all stages): NFKD → strip diacritics → lowercase → remove apostrophes → punctuation to space → collapse whitespace → small per-token abbreviation map (legal suffixes, street types, including French forms) → extract numeric tokens separately (street numbers; 5-digit US ZIP; 6-digit Indian PIN; 5-digit French postcode).

**Blocking (Stage A).** Within country, take the union of several top-K retrievals from S1 to S2 ∪ S3:

- char 3-gram TF-IDF cosine on name (top 20)
- char 3-gram TF-IDF cosine on name + address (top 20)
- word TF-IDF cosine on address (top 10)
- optional: multilingual dense embeddings (bge-m3 or multilingual-e5, both MIT) top 10 for semantic and word-order cases

Add the reverse direction (each S2/S3 record's top-3 S1) to catch cases where the S1 string is short. Measure recall against training ground truth and the reduction ratio. Target at least 98% recall at no more than ~50 candidates per entity. This is a handful of sparse matrix products, seconds to minutes even at 100k records.

**Matching (Stage B).** LightGBM on roughly 40–60 features: the similarity family above on name, on address, on name + address, and crossed (S1 name vs S2 address, because landmark and trade-name text leaks across fields); numeric-token agreement (three-state); length and token-count deltas; IDF-weighted shared-token mass; name-frequency and address-frequency in S1; competition and rank features; a source indicator (S2 vs S3, since each vendor has a systematic style); country as a categorical with unknown values handled (never one-hot to a fixed set). GroupKFold by S1 entity. Then a multilingual cross-encoder (mdeberta-v3-base or xlm-roberta-base, both MIT; Ditto-style serialisation) fine-tuned on the same pairs, stacked into the GBDT or averaged. Optional cascade: an Apache-2.0 7B LLM (Qwen2.5-7B-Instruct) as a judge only on the ambiguous band (0.3 < p < 0.8), which is a small fraction of pairs.

**Decoding (Stage C).** Calibrate → expected-F0.5 subset selection per entity → enforce one parent per vendor record (keep the highest-scoring claim; drop every claim when the top-two margin is below a tuned gap) → recompute the expected-F choice if the set changed.

**France (Stage D).** (a) Leave-one-country-out on train (US → India and India → US) as the proxy for the France gap; keep only features that survive it. (b) On French test records, take high-confidence predictions as pseudo-labels and self-train or recalibrate. (c) Optionally fit an unsupervised Fellegi-Sunter model (Splink, MIT) on French pairs via EM as a label-free ensemble member. (d) Check that the predicted match rate and singleton rate for France are close to the training prior; a large deviation signals broken calibration.

## 7. Validation protocol

- Split by S1 entity (GroupKFold) and keep the full S2/S3 pool visible to blocking in every fold so distractor density matches test.
- Implement the metric exactly as in section 3 and score at the entity level, never the pair level.
- Report per country, per source, per match-count bucket, and singletons separately.
- Leave-one-country-out as the France proxy.
- Treat the public leaderboard as one more fold, not the objective. It is a subset; private is the remainder.

## 8. Caveats and open risks

1. **Ground-truth coverage of S2/S3 is unknown** and flips the optimal strategy between assignment and abstention. Measure it first.
2. **The data may be synthetic.** If names and addresses were generated and then noised by a script, the noise is consistent and learnable, hard negatives were probably injected deliberately, and artefacts (id ordering, length patterns) may leak. Check for id leakage and do not use it; reviewers will read the code.
3. **The ground truth itself may be imperfect.** Some pairs are undecidable from name and address alone. Do not chase the last 2%.
4. **Country label reliability across sources.** [verify] If it is ever inconsistent within a ground-truth pair, blocking on country silently caps recall.
5. **Normalisation dictionaries are domain knowledge, not lookups.** But libpostal-style parsers embed external gazetteers; avoid them to keep the fair-play review clean. Regex is enough.
6. **Model licensing.** Llama and Gemma are not MIT/Apache. Use Qwen2.5 / Qwen3 (Apache), Mistral-7B (Apache), DeBERTa, xlm-r, e5, bge (MIT). Record licences in the methodology document.
7. **Blocking audit.** candidate_pairs.tsv is reviewed for reduction ratio; a degenerate all-pairs candidate set looks bad even when the score is fine. Keep K bounded.
8. **Over-engineering risk in 72 hours.** A GBDT plus exact-decoding baseline should be on the leaderboard within the first 8 hours; everything else is incremental.
9. **Calibration shift on France** can silently push the decoding rule toward over- or under-predicting. Monitor the predicted match rate.

## 9. First-hour checklist when data arrives

- Sizes per source and per country; id format; any ordering leak between S1 ids and matched S2/S3 ids.
- Singleton rate; match-count histogram; S2-only / S3-only / both breakdown.
- Ground-truth coverage of S2 and S3 ids (orphan rate).
- Do ground-truth pairs always agree on country?
- Does any S2/S3 id appear under two S1 ids?
- S1 self-near-duplicates.
- Sample 50 matched pairs per source and per country and catalogue the edit types by eye; this reveals what S2 does versus what S3 does.
- Name-frequency and address-frequency distributions in S1 (chain and shared-building prevalence).
- Blocking recall of the simplest char-3-gram top-20 retrieval, as the first ceiling.

## 10. 72-hour plan

- H0–2: EDA checklist above.
- H2–8: normalisation, blocking, metric, GBDT, exact decoding, validator, first submission.
- H8–24: error analysis by bucket, competition features, calibration, leave-one-country-out.
- H24–48: cross-encoder, stacking, France pseudo-labels, optional LLM-judge cascade.
- H48–64: ablations, seed averaging, freeze.
- H64–72: README, pinned requirements, methodology document, validator run, zip.
