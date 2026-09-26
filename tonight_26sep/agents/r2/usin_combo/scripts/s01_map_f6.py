"""Reconstruct F6's split (HOLD/MT/ENC), pool_q order (qi -> vendor entity id) and s1_train order (di -> S1 id);
verify against F6's v_scores (label=1 rows, D_v groups). Output work/f6_map_{s1,pool}.parquet"""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '8')
import numpy as np, polars as pl
RAW = '/home/arush/amlc_ws/raw/dataset/train'
W = '/home/arush/amlc_ws/agents/r2/usin_combo/work'
def rd(p):
    return pl.read_csv(p, separator='\t', quote_char=None, infer_schema=False, columns=['entity_id', 'country'])
s1 = rd(f'{RAW}/train_source1.tsv').with_row_index('di')
print('s1', s1.height, dict(s1.group_by('country').len().iter_rows()))
# ---- split exactly as F6 split.py
sp_in = s1.select('entity_id', 'country').sort('entity_id')
rng = np.random.default_rng(42)
parts = []
for (c,), g in sp_in.group_by(['country'], maintain_order=True):
    ids = g['entity_id'].to_numpy()
    perm = rng.permutation(len(ids))
    n_hold = int(round(0.10 * len(ids))); n_mt = int(round(0.05 * len(ids)))
    split = np.empty(len(ids), dtype=object)
    split[perm[:n_hold]] = 'HOLD'; split[perm[n_hold:n_hold + n_mt]] = 'MT'; split[perm[n_hold + n_mt:]] = 'ENC'
    for grp in ('HOLD', 'MT'):
        idx = np.where(split == grp)[0]
        rng.choice(idx, int(round(0.53 * len(idx))), replace=False)
    parts.append(pl.DataFrame({'entity_id': ids, 'country': [c] * len(ids), 'split': split.tolist()}))
    print('country group', c, len(ids))
sp = pl.concat(parts)
s1 = s1.join(sp.select('entity_id', 'split'), on='entity_id', how='left')
# hash half TUNE/REPORT as in decision_study (polars hash(42) of id) -- version dependent, keep anyway
s1 = s1.with_columns(pl.when(pl.col('entity_id').hash(42) % 2 == 0).then(pl.lit('TUNE')).otherwise(pl.lit('REPORT')).alias('half'))
# ---- vendors
pairs = pl.read_parquet('/home/arush/amlc_ws/f2/data/pairs.parquet').rename({'a': 's1', 'b': 'm'})
s23 = pl.concat([rd(f'{RAW}/train_source{i}.tsv').with_columns(pl.lit(i).alias('src')) for i in (2, 3)]).with_row_index('n23')
s23 = s23.join(pairs.select(pl.col('m').alias('entity_id'), 's1'), on='entity_id', how='left').sort('n23')
s23 = s23.join(sp.select(pl.col('entity_id').alias('s1'), pl.col('split').alias('s1_split')), on='s1', how='left').sort('n23')
pool = s23.filter(pl.col('s1').is_null() | (pl.col('s1_split') != 'ENC')).sort('n23').with_row_index('qi')
print('pool', pool.height, dict(pool.group_by('src').len().iter_rows()))
r1 = np.random.default_rng(42); g = np.where(r1.random(pool.height) < 0.5, 'D_mt', 'D_v')
pool = pool.with_columns(pl.when(pl.col('s1_split').is_null()).then(pl.Series(g)).otherwise(pl.col('s1_split')).alias('grp'))
# ---- verify with v_scores
V = pl.read_parquet('/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet')
vq = V.select('qi', 'grp', 'src', 'country').unique('qi').join(pool.select('qi', pl.col('grp').alias('grp_r'), pl.col('src').alias('src_r'),
                                                                        pl.col('country').alias('c_r')), on='qi', how='left')
print('qi grp agree', (vq['grp'] == vq['grp_r']).mean(), 'src agree', (vq['src'] == vq['src_r']).mean(), 'country agree', (vq['country'] == vq['c_r']).mean())
L = V.filter(pl.col('label') == 1).select('qi', 'di').join(pool.select('qi', 's1'), on='qi', how='left').join(
    s1.select('di', pl.col('entity_id').alias('s1_at_di'), 'split'), on='di', how='left')
print('label1 rows', L.height, 'true s1 agrees', (L['s1'] == L['s1_at_di']).mean(), 'split at di', dict(L.group_by('split').len().iter_rows()))
s1.write_parquet(f'{W}/f6_map_s1.parquet')
pool.select('qi', 'entity_id', 'src', 'country', 's1', 's1_split', 'grp').write_parquet(f'{W}/f6_map_pool.parquet')
print('HOLD S1 by country', dict(s1.filter(pl.col('split') == 'HOLD').group_by('country').len().iter_rows()))
