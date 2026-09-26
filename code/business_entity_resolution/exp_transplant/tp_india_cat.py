"""exp26/transplant gate: categorise the REAL India evaluation pairs (exp26/ce_loco hub train_pairs_India.parquet, S1
outside the LOCO universe, never trained on by the gate CEs) with the forensics cells (fx.categorize) and the
category-swap sub-cell of an_q5 (A1 same street+number, N5 one word replaced by a different word, both words in the
India top-300 S1 name tokens, added word not a suffix-noise word). Output gate/india_real_cat.parquet."""
import sys, time
sys.path.insert(0, '/data/amlc/exp26/forensics')
import polars as pl
from fx import prep, categorize, join_pairs, R, CAT_A, CAT_N

O = '/data/amlc/exp26/transplant/gate'
T0 = time.time()
p = pl.read_parquet('/data/amlc/exp26/ce_loco/hub/train_pairs_India.parquet', columns=['s1_id', 'cand_id', 'label', 'split'])
L = prep(pl.scan_parquet(f'{R}/norm/s1.parquet')).join(p.select(pl.col('s1_id').alias('entity_id')).unique().lazy(), on='entity_id').collect()
V = prep(pl.concat([pl.scan_parquet(f'{R}/norm/{x}.parquet') for x in ('s2', 's3')])).join(
    p.select(pl.col('cand_id').alias('entity_id')).unique().lazy(), on='entity_id').collect().unique('entity_id', keep='first')
L = L.unique('entity_id', keep='first')
print('prep', L.height, V.height, f'{time.time() - T0:.0f}s', flush=True)
ids = p.select('s1_id').unique().sort('s1_id').with_columns((pl.int_range(pl.len()) % 4).alias('chunk'))
p = p.join(ids, on='s1_id')
parts = []
for c in range(4):
    P = categorize(join_pairs(p.filter(pl.col('chunk') == c).drop('chunk'), L, V))
    parts.append(P.select('s1_id', 'cand_id', 'label', 'split', 'arel', 'nrel', 'nrel_tt', 'w_add', 'w_drop', 'num_shift', 'legal_1', 'legal_2'))
    print('chunk', c, P.height, f'{time.time() - T0:.0f}s', flush=True)
out = pl.concat(parts)
top = set(pl.read_csv('/data/amlc/exp26/forensics/top300_s1_name_tokens.csv').filter(pl.col('country') == 'india')['t'].to_list())
suf = ['center', 'services', 'service', 'partners', 'co', 'company']
out = out.with_columns((pl.col('arel').eq(CAT_A[1]) & pl.col('nrel').eq(CAT_N[5]) & pl.col('w_drop').is_in(list(top))
                        & pl.col('w_add').is_in(list(top)) & ~pl.col('w_add').is_in(suf)).alias('cat_swap'))
out.write_parquet(f'{O}/india_real_cat.parquet')
print('done', out.height, 'category-swap pairs', out['cat_swap'].sum(), 'P(true|swap)', round(out.filter('cat_swap')['label'].mean(), 4),
      f'{time.time() - T0:.0f}s', flush=True)
