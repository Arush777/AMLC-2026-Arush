"""Index maps for F6's test files: di = test_source1 row, qi = concat(test_source2, test_source3) row (hypothesis; verified
against F6's submitted decisions below). Writes data/test_s1_map.parquet, data/test_v_map.parquet and
data/f6_ce_<name>.parquet = (s1_id, cand_id, country, ce) for every F6 test candidate pair."""
import sys, time
import numpy as np, polars as pl
W = '/home/arush/amlc_ws'; P = f'{W}/agents/r2/postproc'
t0 = time.time()
rd = lambda f: pl.read_csv(f, separator='\t', quote_char=None, infer_schema=False, columns=['entity_id', 'country'])
s1 = rd(f'{W}/raw/dataset/test/test_source1.tsv').with_row_index('di')
v = pl.concat([rd(f'{W}/raw/dataset/test/test_source2.tsv'), rd(f'{W}/raw/dataset/test/test_source3.tsv')]).with_row_index('qi')
s1.write_parquet(f'{P}/data/test_s1_map.parquet'); v.write_parquet(f'{P}/data/test_v_map.parquet')
print('S1', s1.height, 'vendors', v.height, f'[{time.time()-t0:.0f}s]', flush=True)
base = pl.read_csv(f'{W}/amlc-scored/submissions/matching_results_0.98725.tsv', separator='\t', quote_char=None, infer_schema=False)
f6 = base.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').filter(
    pl.col('matched_entity_ids') != '').select(pl.col('source1_entity_id').alias('s1_id'), pl.col('matched_entity_ids').alias('cand_id'))
f6.write_parquet(f'{P}/data/f6_sel_all.parquet')
for name in ('reranker_bgerr_full', 'reranker_e5b_name', 'reranker_e5b_addr'):
    c = pl.read_parquet(f'{W}/f6/models/{name}/test_ce.parquet')
    c = c.join(s1.select('di', pl.col('entity_id').alias('s1_id'), 'country'), on='di', how='left').join(
        v.select('qi', pl.col('entity_id').alias('cand_id'), pl.col('country').alias('vc')), on='qi', how='left')
    bad = c.filter(pl.col('country') != pl.col('vc')).height
    cov = f6.join(c.select('s1_id', 'cand_id'), on=['s1_id', 'cand_id'], how='semi').height
    print(f'{name}: {c.height:,} pairs, country mismatch {bad:,}, F6 selected pairs covered {cov:,}/{f6.height:,}; by country',
          dict(c.group_by('country').len().iter_rows()), f'[{time.time()-t0:.0f}s]', flush=True)
    c.select('s1_id', 'cand_id', 'country', 'ce').write_parquet(f'{P}/data/f6_ce_{name.split("_", 1)[1]}.parquet')
