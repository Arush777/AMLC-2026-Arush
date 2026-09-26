"""exp26/f2 step A (box): cross-encoder scoring inputs for the France-aware CE (FR-CE) route.
Text = raw_name | raw_address (name only if no address), exactly as scripts/ce_prep.py (tables from /data/amlc/norm).
A(i)  France test rows of exp26/mech/cands_fr_test_mx.parquet with w50 test cal (output_lgb_dense_w50/pair_probs) > 1e-4
      OR rank_e5_full <= 5  -> score/fr_test_part{k}.parquet
A(ii) US/IN training rows of exp26/mech/cands_w50_train_mx.parquet with OOF cal (models/lgb_dense_w50/oof) > 1e-4
      -> score/usin_train_part{k}.parquet
Also the real US/IN validation split of ce/train_pairs.parquet per country -> ce/val_real_{all,us,india}.parquet."""
import os, time, polars as pl
R = '/data/amlc'; O = f'{R}/exp26/f2'; T0 = time.time()
def log(*a): print(f'[+{time.time() - T0:5.0f}s]', *a, flush=True)
def texts(tables):
    d = pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'raw_name', 'raw_address']) for t in tables])
    a = pl.col('raw_address').fill_null('').str.strip_chars(); n = pl.col('raw_name').fill_null('').str.strip_chars()
    return d.select('entity_id', pl.when(a != '').then(n + ' | ' + a).otherwise(n).alias('text'))
def shard(df, name, n):
    df = df.with_row_index('i').with_columns((pl.col('i') % n).alias('part')).drop('i')
    for k in range(n):
        df.filter(pl.col('part') == k).drop('part').write_parquet(f'{O}/score/{name}_part{k}.parquet')
    log(name, df.height, 'rows in', n, 'shards')

# ---- A(i) France test
fr = pl.scan_parquet(f'{R}/exp26/mech/cands_fr_test_mx.parquet').select('s1_id', 'cand_id', 'rank_e5_full')
pp = pl.scan_parquet(f'{R}/output_lgb_dense_w50/pair_probs.parquet').select('s1_id', 'cand_id', 'cal')
fr = fr.join(pp, on=['s1_id', 'cand_id'], how='left').collect()
log('France cands', fr.height, 'S1', fr['s1_id'].n_unique(), 'with w50 cal', fr['cal'].is_not_null().sum())
keep = (pl.col('cal') > 1e-4) | (pl.col('rank_e5_full') <= 5)
a1 = fr.filter(keep).select('s1_id', 'cand_id')
log('A(i) kept', a1.height, f'({a1.height / fr.height:.4f})', 'S1', a1['s1_id'].n_unique(),
    '| cal>1e-4', fr.filter(pl.col('cal') > 1e-4).height, '| rank<=5', fr.filter(pl.col('rank_e5_full') <= 5).height)
t1 = texts(['t1']).rename({'entity_id': 's1_id', 'text': 'text_a'}); tv = texts(['t2', 't3']).rename({'entity_id': 'cand_id', 'text': 'text_b'})
a1 = a1.join(t1, on='s1_id').join(tv, on='cand_id'); del t1, tv
log('A(i) with texts', a1.height)
shard(a1, 'fr_test', 2); del a1, fr

# ---- A(ii) US/IN training universe
oof = pl.read_parquet(f'{R}/models/lgb_dense_w50/oof.parquet', columns=['s1_id', 'cand_id', 'label', 'cal'])
a2 = oof.filter(pl.col('cal') > 1e-4)
log('OOF rows', oof.height, 'S1', oof['s1_id'].n_unique(), '| A(ii) cal>1e-4', a2.height,
    'positives kept', int(a2['label'].sum()), 'of', int(oof['label'].sum()))
mx = pl.scan_parquet(f'{R}/exp26/mech/cands_w50_train_mx.parquet').select('s1_id', 'cand_id')
a2 = a2.select('s1_id', 'cand_id').join(mx.collect(), on=['s1_id', 'cand_id'], how='semi')
log('A(ii) present in mx cands', a2.height)
s1 = texts(['s1']).rename({'entity_id': 's1_id', 'text': 'text_a'}); sv = texts(['s2', 's3']).rename({'entity_id': 'cand_id', 'text': 'text_b'})
a2 = a2.join(s1, on='s1_id').join(sv, on='cand_id'); del sv
log('A(ii) with texts', a2.height)
shard(a2, 'usin_train', 4); del a2

# ---- real US/IN validation split of ce/train_pairs (v1 CE val), per country
tp = pl.read_parquet(f'{R}/ce/train_pairs.parquet')
cty = pl.read_parquet(f'{R}/norm/s1.parquet', columns=['entity_id', 'country']).rename({'entity_id': 's1_id'})
va = tp.filter(pl.col('split') == 'val').join(cty, on='s1_id', how='left')
va.drop('country').write_parquet(f'{O}/ce/val_real_all.parquet')
for c in ('us', 'india'):
    v = va.filter(pl.col('country').str.to_lowercase() == c).drop('country'); v.write_parquet(f'{O}/ce/val_real_{c}.parquet')
    log('val_real', c, v.height, 'pos share', round(v['label'].mean(), 4))
log('val_real_all', va.height, va.group_by('country').len().to_dicts())
log('F2_PREP_DONE')
