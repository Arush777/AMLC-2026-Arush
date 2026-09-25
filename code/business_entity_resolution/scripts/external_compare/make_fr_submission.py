"""Build a submission: US/India from the fine-tuned run (post-fixed file), France re-decoded from a run's saved pair
probabilities with a logit shift and optional 5 S2 / 6 S3 cap (the setting chosen on the French synthetic bench).
Usage: make_fr_submission.py FR_PAIR_PROBS DELTA CAP(0/1) USIN_MATCHING OUT_TSV"""
import sys, numpy as np, polars as pl
sys.path.insert(0, '/data/amlc/code')
from src.decode import decode_arrays
probs, delta, cap, usin, out = sys.argv[1], float(sys.argv[2]), sys.argv[3] == '1', sys.argv[4], sys.argv[5]
t1 = pl.read_parquet('/data/amlc/parquet/t1.parquet', columns=['entity_id', 'country'])
fr = t1.filter(pl.col('country').str.to_lowercase() == 'france').select(pl.col('entity_id').alias('s1_id'))
pp = pl.read_parquet(probs, columns=['s1_id', 'cand_id', 'cal']).join(fr, on='s1_id', how='semi')
c = np.clip(pp['cal'].to_numpy().astype(np.float64), 1e-6, 1 - 1e-6); p = 1 / (1 + np.exp(-(np.log(c / (1 - c)) + delta)))
r = decode_arrays(pp['s1_id'].to_numpy(), p, method='expected_f', n_jobs=12)
d = pp.select('s1_id', 'cand_id').with_columns(pl.Series('p', p), pl.Series('sel', np.asarray(r.selected, dtype=bool)))
s = d.filter(pl.col('sel')).sort('p', descending=True).unique('cand_id', keep='first')
if cap:
    s = s.with_columns(pl.col('cand_id').str.slice(0, 2).alias('src')).with_columns(pl.col('p').rank('ordinal', descending=True).over(['s1_id', 'src']).alias('r'))
    s = s.filter(((pl.col('src') == 'S2') & (pl.col('r') <= 5)) | ((pl.col('src') == 'S3') & (pl.col('r') <= 6)))
s = s.with_columns(pl.col('p').rank('ordinal', descending=True).over('s1_id').alias('rk')).filter(pl.col('rk') <= 11).select('s1_id', 'cand_id')
u = pl.read_csv(usin, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id': 's1_id'})
u = u.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids': 'cand_id'})
u = u.filter(pl.col('cand_id') != '').join(fr, on='s1_id', how='anti')
allp = pl.concat([u, s])
assert allp.select('cand_id').is_duplicated().sum() == 0, 'a vendor record has two parents'
g = allp.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
ordr = pl.read_parquet('/data/amlc/parquet/t1.parquet', columns=['entity_id']).rename({'entity_id': 'source1_entity_id'})
res = ordr.join(g.rename({'s1_id': 'source1_entity_id'}), on='source1_entity_id', how='left', maintain_order='left').with_columns(pl.col('matched_entity_ids').fill_null(''))
res.write_csv(out, separator='\t', quote_style='never')
print('France pairs', s.height, '| US/India pairs', u.height, '| rows', res.height, '| empty', (res['matched_entity_ids'] == '').sum())
