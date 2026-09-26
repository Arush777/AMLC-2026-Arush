"""Test-side disagreement: F6's US/IN decisions (matching_results_0.98725.tsv) vs our CE model's test predictions
(box output_lgb_dense_ft_ce/pair_probs.parquet: fold-0 model of lgb_dense_ft_ce, isotonic cal, decoder+one-parent `selected`)."""
import sys, time
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
t0 = time.time()
t1 = pl.read_csv('/home/arush/amlc_ws/raw/dataset/test/test_source1.tsv', separator='\t', quote_char=None, infer_schema=False,
                 columns=['entity_id', 'country']).rename({'entity_id': 's1_id'})
usin = t1.filter(pl.col('country').is_in(['US', 'India']))
f6 = pl.read_csv('/home/arush/amlc_ws/amlc-scored/submissions/matching_results_0.98725.tsv', separator='\t', infer_schema=False)
f6 = f6.rename({'source1_entity_id': 's1_id'}).with_columns(pl.col('matched_entity_ids').str.split(',')).explode('matched_entity_ids').rename(
    {'matched_entity_ids': 'cand_id'}).filter(pl.col('cand_id').is_not_null() & (pl.col('cand_id') != ''))
f6 = f6.join(usin, on='s1_id')
print('F6 US/IN pairs', f6.height, dict(f6.group_by('country').len().iter_rows()), 'dup vendors', f6.height - f6['cand_id'].n_unique())
pp = pl.read_parquet(f'{W}/box/out_ft_ce/pair_probs.parquet').join(usin, on='s1_id')
print('our US/IN test rows', pp.height, 'selected', pp['selected'].sum(), f'{time.time()-t0:.0f}s')
f6_owner = f6.select('cand_id', pl.col('s1_id').alias('f6_owner'))
X = pp.join(f6.select('s1_id', 'cand_id', pl.lit(True).alias('sel_f6')), on=['s1_id', 'cand_id'], how='full', coalesce=True)
X = X.with_columns(pl.col('sel_f6').fill_null(False), pl.col('selected').fill_null(False))
X = X.drop('country').join(t1, on='s1_id', how='left').join(f6_owner, on='cand_id', how='left')
X.write_parquet(f'{W}/test_usin_union.parquet')
print('classes:')
print(X.group_by('country').agg(both=(pl.col('sel_f6') & pl.col('selected')).sum(), f6_only=(pl.col('sel_f6') & ~pl.col('selected')).sum(),
      ours_only=(~pl.col('sel_f6') & pl.col('selected')).sum(), f6_not_in_our_cands=(pl.col('sel_f6') & pl.col('cal').is_null()).sum()))
nS = dict(usin.group_by('country').len().iter_rows())
for t in (0.9, 0.95, 0.98, 0.99, 0.995):
    A = X.filter(~pl.col('sel_f6') & (pl.col('cal') >= t) & pl.col('f6_owner').is_null())
    A = A.sort('cal', descending=True).unique('cand_id', keep='first')
    print(f'ADD cal>={t}, F6-unassigned vendor: {A.height} pairs', {c: (n, round(n / nS[c] * 30106 * (18067 if c == "US" else 12039) / 30106, 1))
          for c, n in A.group_by('country').len().iter_rows()}, '(count, scaled to O-size per country)')
print(f'{time.time()-t0:.0f}s')
