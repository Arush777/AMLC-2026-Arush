# AMLC 2026 — Business Entity Resolution pipeline

End-to-end reproduction: data -> normalisation -> candidate generation -> pair scoring -> fusion model -> decoding -> output.
All stages use only the provided data. Models: intfloat/multilingual-e5-large (MIT, 560M) for dense retrieval and cosine
features; LightGBM (MIT) as the fusion model. No external lookups.

## Layout
- `src/normalize.py`        three-country name/address normaliser (legal forms, street types, states, junk, numbers)
- `scripts/preprocess_normalize.py`  applies it to all six tables -> `norm/*.parquet` (with the learned Indic->Latin lexicon)
- `scripts/build_translit_lexicon.py` learns the Indic->Latin token lexicon from training pairs -> `artifacts/`
- `src/blocking.py`         TF-IDF char-3gram / word candidate search (sparse top-K), recall study with `--gt`
- `hf_jobs/encode_e5.py`    encodes all records with multilingual-e5-large (two text variants) -> `emb/`
- `scripts/dense_retrieval.py` GPU nearest-neighbour candidates from the e5 vectors (top-30 full text + top-10 name)
- `src/add_pair_scores.py`  per-pair e5 cosines and BM25 word score
- `src/features.py`         70 pair features (string, address/number agreement, frequency, competition margins, sims)
- `src/train_matcher.py`    LightGBM fusion model; 5-fold GroupKFold by S1 entity; isotonic calibration; expected-F0.5 decode
- `src/decode.py`           exact expected-F0.5 subset decoder (Poisson-binomial DP) + one-parent rule
- `src/metric.py`           exact macro-F0.5 scorer for the challenge format
- `src/predict.py`          scores test candidates, decodes, writes `output/matching_results.tsv` + `candidate_pairs.tsv`, runs the validator
- `scripts/pipeline_dense.sh`, `scripts/pipeline_test_box.sh`, `scripts/pipeline_train_box.sh`  orchestration used on AWS
- `scripts/embed_eval.py`, `scripts/embed_f05.py`, `scripts/bm25_eval.py`  zero-shot model evaluations

## Reproduce (paths as used on the box; adjust ROOT)
```bash
pip install -r requirements.txt
# 1. normalise
ROOT=/data/amlc WORKERS=16 python scripts/preprocess_normalize.py           # needs artifacts/translit_*.json (or run build_translit_lexicon.py)
# 2a. dense candidates (GPU): encode then retrieve
python hf_jobs/encode_e5.py                                                   # -> emb/e5_full, emb/e5_name
python scripts/dense_retrieval.py --split train --out dense/train_cands.parquet --gt raw/dataset/train/train_ground_truth.tsv
python scripts/dense_retrieval.py --split test  --out dense/test_cands.parquet
# 2b. (alternative) TF-IDF candidates on CPU
python -m src.blocking --norm-dir norm --split test --out blocking/test_cands.parquet --backend sdt --workers 16 --reverse-cap 20
# 3. pair scores
python -m src.add_pair_scores --cands dense/train_cands.parquet --out dense/train_cands_scored.parquet --norm-dir norm --split train --bm25
python -m src.add_pair_scores --cands dense/test_cands.parquet  --out dense/test_cands_scored.parquet  --norm-dir norm --split test  --bm25
# 4. fusion model (5-fold CV report + models)
python -m src.train_matcher --cands dense/train_cands_scored.parquet --norm-dir norm --pairs parquet/pairs.parquet --gt parquet/gt.parquet --folds 5 --max-s1 300000 --out-dir models/lgb_dense
# 5. predict + validate
python -m src.predict --cands dense/test_cands_scored.parquet --norm-dir norm --model-dir models/lgb_dense --s1 parquet/t1.parquet --out-dir output --validator raw/utils/validate_submission.py --test-dir raw/dataset/test
```
Held-out results (5-fold GroupKFold by S1 entity, exact challenge metric, singletons included): dense-route model macro F0.5 0.9750
over 300,000 entities (US 0.9767, India 0.9725); TF-IDF-route model 0.9743 over 200,000 entities.
