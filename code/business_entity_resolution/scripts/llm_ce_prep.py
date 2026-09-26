"""LLM cross-encoder (exp26/llm_ce) data, built on the box. Text = raw_name | raw_address (name only if no address),
exactly as scripts/ce_prep.py; the job turns a pair into 'A: <text_a>\nB: <text_b>'.
Writes to OUT_DIR/hub/:
  loco_train_{US,India}.parquet  exp26/ce_loco/hub/train_pairs_<C>.parquet (S1 outside the 300k LOCO universe, positives +
                                 4 hardest stock-cosine negatives): N_LOCO train rows (random, seed 7) + the whole val split.
  loco_score.parquet             LOCO-universe rows with cal > 1e-3 in models/loco_dense_India OR loco_dense_US oof (the V0
                                 flags on the same stock candidates; same 300k S1 universe), texts from norm s1 / s2,s3.
  w50_oof.parquet                models/lgb_dense_w50/oof.parquet rows with cal > 1e-3 (France-route held-out rows).
  fr_test.parquet                France S1 rows with cal > 1e-3 in output_lgb_dense_w50 OR output_dense_1fold_probs pair_probs.
Usage: llm_ce_prep.py OUT_DIR"""
import os, sys, time, polars as pl
R = '/data/amlc'; O = sys.argv[1]; H = f'{O}/hub'; os.makedirs(H, exist_ok=True)
N_LOCO, SEED, T0 = 200_000, 7, time.time()
def log(*a): print(f'[+{time.time() - T0:5.0f}s]', *a, flush=True)
def texts(tables, ids):
    d = pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'raw_name', 'raw_address']) for t in tables])
    d = d.join(ids, on='entity_id', how='semi').unique('entity_id', keep='first')
    a = pl.col('raw_address').fill_null('').str.strip_chars(); n = pl.col('raw_name').fill_null('').str.strip_chars()
    return d.select('entity_id', pl.when(a != '').then(n + ' | ' + a).otherwise(n).alias('text'))
def with_texts(rows, s1_tables, rec_tables):
    ta = texts(s1_tables, rows.select(pl.col('s1_id').alias('entity_id')).unique()).rename({'entity_id': 's1_id', 'text': 'text_a'})
    tb = texts(rec_tables, rows.select(pl.col('cand_id').alias('entity_id')).unique()).rename({'entity_id': 'cand_id', 'text': 'text_b'})
    out = rows.join(ta, on='s1_id', how='left').join(tb, on='cand_id', how='left')
    miss = out.select(pl.col('text_a').is_null().sum(), pl.col('text_b').is_null().sum()).row(0)
    return out.with_columns(pl.col('text_a').fill_null(''), pl.col('text_b').fill_null('')), miss
for C in ('US', 'India'):
    d = pl.read_parquet(f'{R}/exp26/ce_loco/hub/train_pairs_{C}.parquet')
    x = pl.concat([d.filter(pl.col('split') == 'train').sample(N_LOCO, seed=SEED, shuffle=True), d.filter(pl.col('split') == 'val')])
    x.write_parquet(f'{H}/loco_train_{C}.parquet')
    log(C, 'loco train pairs', x.group_by('split', 'label').len().sort('split', 'label').to_dicts())
u = pl.concat([pl.scan_parquet(f'{R}/models/loco_dense_{C}/oof.parquet').filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id')
               for C in ('India', 'US')]).unique().collect().sort('s1_id', 'cand_id')
u, miss = with_texts(u, ['s1'], ['s2', 's3']); u.write_parquet(f'{H}/loco_score.parquet'); log('loco_score rows', u.height, 'missing texts', miss)
w = pl.scan_parquet(f'{R}/models/lgb_dense_w50/oof.parquet').filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id').collect()
w, miss = with_texts(w, ['s1'], ['s2', 's3']); w.write_parquet(f'{H}/w50_oof.parquet'); log('w50_oof rows', w.height, 'missing texts', miss)
fr = pl.read_parquet(f'{R}/norm/t1.parquet', columns=['entity_id', 'country']).filter(pl.col('country').str.to_lowercase() == 'france')
fr = fr.select(pl.col('entity_id').alias('s1_id')).unique()
t = pl.concat([pl.scan_parquet(f'{R}/{f}/pair_probs.parquet').join(fr.lazy(), on='s1_id', how='semi').filter(pl.col('cal') > 1e-3)
               .select('s1_id', 'cand_id') for f in ('output_lgb_dense_w50', 'output_dense_1fold_probs')]).unique().collect().sort('s1_id', 'cand_id')
t, miss = with_texts(t, ['t1'], ['t2', 't3']); t.write_parquet(f'{H}/fr_test.parquet'); log('fr_test rows', t.height, 'S1', t['s1_id'].n_unique(), 'missing texts', miss)
log('PREP_DONE')
