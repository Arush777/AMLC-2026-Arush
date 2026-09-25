"""Scoring sets for the France v2 route (blend = WiSE-50 candidates): held-out (blend OOF cal > 1e-3), test France
(blend test pair_probs, France S1, cal > 1e-3), French bench mix protocol (blend bench pair_probs, cal > 1e-3)."""
import polars as pl
R = '/data/amlc'; O = f'{R}/ce'
def texts(paths):
    d = pl.concat([pl.read_parquet(p, columns=['entity_id', 'raw_name', 'raw_address']) for p in paths])
    a = pl.col('raw_address').fill_null('').str.strip_chars(); n = pl.col('raw_name').fill_null('').str.strip_chars()
    return d.select('entity_id', pl.when(a != '').then(n + ' | ' + a).otherwise(n).alias('text')).unique('entity_id')
def build(pairs, s1_paths, v_paths, out):
    x = pairs.join(texts(s1_paths).rename({'entity_id': 's1_id', 'text': 'text_a'}), on='s1_id').join(texts(v_paths).rename({'entity_id': 'cand_id', 'text': 'text_b'}), on='cand_id')
    x.write_parquet(f'{O}/{out}.parquet'); print(out, x.height, flush=True)
ho = pl.read_parquet(f'{R}/models/lgb_dense_w50/oof.parquet', columns=['s1_id', 'cand_id', 'cal']).filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id')
build(ho, [f'{R}/norm/s1.parquet'], [f'{R}/norm/s2.parquet', f'{R}/norm/s3.parquet'], 'score_w50_heldout')
fr = pl.read_parquet(f'{R}/norm/t1.parquet', columns=['entity_id', 'country']).filter(pl.col('country') == 'france').select(pl.col('entity_id').alias('s1_id'))
te = pl.scan_parquet(f'{R}/output_lgb_dense_w50/pair_probs.parquet').filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id').collect().join(fr, on='s1_id', how='semi')
build(te, [f'{R}/norm/t1.parquet'], [f'{R}/norm/t2.parquet', f'{R}/norm/t3.parquet'], 'score_w50_test_fr')
U = f'{R}/frsyn/U_mix/norm'
be = pl.read_parquet(f'{R}/frsyn/pred_w50_mix/pair_probs.parquet', columns=['s1_id', 'cand_id', 'cal']).filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id')
build(be, [f'{U}/t1.parquet'], [f'{U}/t2.parquet', f'{U}/t3.parquet'], 'score_bench_mix')
