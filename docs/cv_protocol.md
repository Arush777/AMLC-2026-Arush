# Evaluation protocol (fixed; every experiment reports this first)

1. **Split by Source 1 entity.** GroupKFold, 5 folds, fixed seed, fold assignment saved once to `artifacts/folds.parquet` and reused by every experiment. Singletons and entities that received no candidates stay in the evaluation set.
2. **Never split the pool.** Blocking for held-out entities runs against the full vendor pool of the country, so distractor density equals the test set's.
3. **Score exactly as the organisers do.** F0.5 per entity with the singleton rules, macro-averaged over all held-out entities, via `src/metric.py`. Pair-level AUC or log-loss are diagnostics, never the headline.
4. **Breakdown every time.** Per country, per source, per true-match-count bucket (0, 1, 2, 3, 4, 5+), per noise category (Indic script, domain form, rename, former-name, empty address).
5. **Leave-one-country-out as the France proxy.** Train US only, score India; train India only, score US. Report next to the mixed score. Never tune on the held-out country.
6. **Out-of-fold everything downstream.** Isotonic calibration and decoder settings are fitted on out-of-fold probabilities. Encoder or cross-encoder scores used as fusion features must be out-of-fold for the fusion model's training folds, or come from models trained on a disjoint entity subset.
7. **Report the model's own expectation.** The decoder's mean expected F0.5 over held-out entities is printed next to the realised score; a gap between them means calibration is off.
8. **Public leaderboard is one more fold.** Private is the remainder of the test set; decisions are made on local CV plus leave-one-country-out, not on public deltas.
