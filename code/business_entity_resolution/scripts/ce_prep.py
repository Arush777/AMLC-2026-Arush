"""Cross-encoder data (box). Text = raw_name | raw_address (name only if no address), same for S1 and records.
train_pairs: S1 NOT in the 300k evaluated universe (lgb_dense_ft oof) -> positives among the fine-tuned candidates (<=3)
+ the 4 highest-cosine non-matching candidates; 5k S1 held back as validation.
score_heldout: lgb_dense_ft OOF rows with cal > 1e-3 (99.97% of held-out positives); score_test_part{k}: fine-tuned
test pair_probs with cal > 1e-3, 4 shards."""
import os, polars as pl
R = '/data/amlc'; O = f'{R}/ce'; os.makedirs(O, exist_ok=True)
N_S1, N_VAL, SEED = 180_000, 5_000, 2026
def texts(tables):
    d = pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'raw_name', 'raw_address']) for t in tables])
    a = pl.col('raw_address').fill_null('').str.strip_chars(); n = pl.col('raw_name').fill_null('').str.strip_chars()
    return d.select('entity_id', pl.when(a != '').then(n + ' | ' + a).otherwise(n).alias('text'))
oof = pl.read_parquet(f'{R}/models/lgb_dense_ft/oof.parquet', columns=['s1_id', 'cand_id', 'label', 'cal'])
evals = oof.select('s1_id').unique()
gt = pl.read_parquet(f'{R}/parquet/pairs.parquet').rename({'a': 's1_id', 'b': 'cand_id'}).with_columns(pl.lit(1, pl.Int8).alias('label'))
c = pl.scan_parquet(f'{R}/dense_ft/train_cands_scored.parquet').select('s1_id', 'cand_id', 'sim_e5_full').join(evals.lazy(), on='s1_id', how='anti')
pool = c.select('s1_id').unique().collect().sample(N_S1 + N_VAL, seed=SEED, shuffle=True).with_row_index('i')
pool = pool.with_columns(pl.when(pl.col('i') < N_VAL).then(pl.lit('val')).otherwise(pl.lit('train')).alias('split')).drop('i')
c = c.join(pool.lazy(), on='s1_id').collect().join(gt, on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('label').fill_null(0))
pos = c.filter(pl.col('label') == 1).with_columns(pl.int_range(pl.len()).shuffle(seed=SEED).over('s1_id').alias('r')).filter(pl.col('r') < 3)
neg = c.filter(pl.col('label') == 0).with_columns(pl.col('sim_e5_full').rank('ordinal', descending=True).over('s1_id').alias('r')).filter(pl.col('r') <= 4)
tr = pl.concat([pos.drop('r'), neg.drop('r')]).select('s1_id', 'cand_id', 'label', 'split')
t1 = texts(['s1']); tv = texts(['s2', 's3'])
tr = tr.join(t1.rename({'entity_id': 's1_id', 'text': 'text_a'}), on='s1_id').join(tv.rename({'entity_id': 'cand_id', 'text': 'text_b'}), on='cand_id')
tr.sample(fraction=1.0, shuffle=True, seed=SEED).write_parquet(f'{O}/train_pairs.parquet')
print('train pairs', tr.group_by('split', 'label').len().sort('split', 'label').to_dicts(), flush=True)
ho = oof.filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id')
ho = ho.join(t1.rename({'entity_id': 's1_id', 'text': 'text_a'}), on='s1_id').join(tv.rename({'entity_id': 'cand_id', 'text': 'text_b'}), on='cand_id')
ho.write_parquet(f'{O}/score_heldout.parquet'); print('heldout pairs', ho.height, flush=True)
te = pl.scan_parquet(f'{R}/output_dense_ft/pair_probs.parquet').filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id').collect()
te = te.join(texts(['t1']).rename({'entity_id': 's1_id', 'text': 'text_a'}), on='s1_id').join(texts(['t2', 't3']).rename({'entity_id': 'cand_id', 'text': 'text_b'}), on='cand_id')
te = te.with_row_index('i').with_columns((pl.col('i') % 4).alias('part')).drop('i')
for k in range(4):
    te.filter(pl.col('part') == k).drop('part').write_parquet(f'{O}/score_test_part{k}.parquet')
print('test pairs', te.height, flush=True)
