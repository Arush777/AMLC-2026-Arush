"""Build the US/IN decision file  BASE + ADD  for test.
BASE: f6plus arm-A decisions (default) or F6's submitted US/IN rows.  ADD: pairs (s, v) with second-opinion p >= T, vendor v not
assigned by BASE anywhere, S1 s non-empty in BASE, US/IN only; one S1 per vendor (highest p); F6's caps 5 S2 / 6 S3 per S1 respected
(base pairs first, then adds by p).
usage: s18_build_combined.py <p_file.parquet> <p_col> <T> <tag> [base=A|F6]"""
import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
pf, pcol, T, tag = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
base_kind = sys.argv[5] if len(sys.argv) > 5 else 'A'
OUT = '/home/arush/amlc_ws/agents/r2/usin_combo/out'
t1 = pl.read_csv('/home/arush/amlc_ws/raw/dataset/test/test_source1.tsv', separator='\t', quote_char=None, infer_schema=False,
                 columns=['entity_id', 'country']).rename({'entity_id': 's1_id'})
usin = t1.filter(pl.col('country').is_in(['US', 'India']))
if base_kind == 'A':
    B = pl.read_parquet('/home/arush/amlc_ws/agents/r2/f6plus/out/usin_A_decisions.parquet').select('s1_id', 'cand_id')
else:
    B = pl.read_csv('/home/arush/amlc_ws/amlc-scored/submissions/matching_results_0.98725.tsv', separator='\t', infer_schema=False).rename(
        {'source1_entity_id': 's1_id'}).with_columns(pl.col('matched_entity_ids').str.split(',')).explode('matched_entity_ids').rename(
        {'matched_entity_ids': 'cand_id'}).filter(pl.col('cand_id').is_not_null() & (pl.col('cand_id') != '')).select('s1_id', 'cand_id')
B = B.join(usin, on='s1_id')
assert B['cand_id'].n_unique() == B.height, 'base has a vendor twice'
print(f'base {base_kind}: {B.height} US/IN pairs', dict(B.group_by('country').len().iter_rows()))
P = pl.read_parquet(pf).select('s1_id', 'cand_id', pl.col(pcol).alias('p')).filter(pl.col('p') >= T).join(usin, on='s1_id')
C = P.join(B.select('cand_id'), on='cand_id', how='anti').join(B.select('s1_id').unique(), on='s1_id', how='semi')
C = C.sort('p', descending=True).unique('cand_id', keep='first')
# caps: base pairs count first
cnt = B.with_columns(pl.col('cand_id').str.slice(0, 2).alias('src')).group_by('s1_id', 'src').len().rename({'len': 'nb'})
C = C.with_columns(pl.col('cand_id').str.slice(0, 2).alias('src')).join(cnt, on=['s1_id', 'src'], how='left').with_columns(pl.col('nb').fill_null(0))
C = C.with_columns(pl.col('p').rank('ordinal', descending=True).over(['s1_id', 'src']).alias('r'))
cap = pl.when(pl.col('src') == 'S2').then(5).otherwise(6)
n_capped = C.filter(pl.col('nb') + pl.col('r') > cap).height
C = C.filter(pl.col('nb') + pl.col('r') <= cap).select('s1_id', 'cand_id', 'country', 'p')
D = pl.concat([B.select('s1_id', 'cand_id', 'country'), C.select('s1_id', 'cand_id', 'country')])
assert D['cand_id'].n_unique() == D.height
nS = dict(usin.group_by('country').len().iter_rows())
print(f'ADD p>={T}: {C.height} pairs', {c: (n, f'{n / nS[c] * 1e4:.1f} per 10k S1') for c, n in C.group_by('country').len().iter_rows()},
      f'| dropped by caps {n_capped}')
C.sort('s1_id', 'cand_id').write_csv(f'{OUT}/usin_add_{tag}.tsv', separator='\t')
D.select('s1_id', 'cand_id').sort('s1_id', 'cand_id').write_parquet(f'{OUT}/usin_decisions_{tag}.parquet')
print('wrote', f'{OUT}/usin_add_{tag}.tsv', f'{OUT}/usin_decisions_{tag}.parquet', D.height, 'pairs')
