"""Final test add list on top of arm A: (s, v) with L2 LALLFR test p >= T (0.995, chosen on F6's TUNE half), US/IN S1 only, vendor v
not assigned by A anywhere, S1 s non-empty in A, one S1 per vendor (highest p), caps 5 S2 / 6 S3 / 11 total per S1 (A's pairs first).
Writes out/usin_add_l2_on_A.parquet (s1_id, cand_id) and prints counts."""
import sys, os
import polars as pl
T = float(os.environ.get('T', 0.995))
LF = sys.argv[1]; PCOL = sys.argv[2] if len(sys.argv) > 2 else 'l2_cal'
OUT = '/home/arush/amlc_ws/agents/r2/usin_combo/out'
t1 = pl.read_csv('/home/arush/amlc_ws/raw/dataset/test/test_source1.tsv', separator='\t', quote_char=None, infer_schema=False,
                 columns=['entity_id', 'country']).rename({'entity_id': 's1_id'})
usin = t1.filter(pl.col('country').is_in(['US', 'India']))
A = pl.read_parquet(os.environ.get('BASE', '/home/arush/amlc_ws/agents/r2/f6plus/out/usin_A_decisions.parquet')).select('s1_id', 'cand_id').join(usin, on='s1_id')
assert A['cand_id'].n_unique() == A.height
L = pl.read_parquet(LF).select('s1_id', 'cand_id', pl.col(PCOL).alias('p')).filter(pl.col('p') >= T).join(usin, on='s1_id')
C = L.join(A.select('cand_id'), on='cand_id', how='anti').join(A.select('s1_id').unique(), on='s1_id', how='semi')
C = C.sort('p', descending=True).unique('cand_id', keep='first').with_columns(pl.col('cand_id').str.slice(0, 2).alias('src'))
Asrc = A.with_columns(pl.col('cand_id').str.slice(0, 2).alias('src'))
nb = Asrc.group_by('s1_id', 'src').len().rename({'len': 'nb'}); nt = Asrc.group_by('s1_id').len().rename({'len': 'nt'})
C = C.join(nb, on=['s1_id', 'src'], how='left').join(nt, on='s1_id', how='left').with_columns(pl.col('nb').fill_null(0), pl.col('nt').fill_null(0))
C = C.with_columns(pl.col('p').rank('ordinal', descending=True).over(['s1_id', 'src']).alias('r'), pl.col('p').rank('ordinal', descending=True).over('s1_id').alias('rt'))
cap = pl.when(pl.col('src') == 'S2').then(5).otherwise(6)
keep = C.filter((pl.col('nb') + pl.col('r') <= cap) & (pl.col('nt') + pl.col('rt') <= 11))
keep.select('s1_id', 'cand_id').sort('s1_id', 'cand_id').write_parquet(f'{OUT}/usin_add_l2_on_A.parquet')
nS = dict(usin.group_by('country').len().iter_rows())
print(f'T={T}: candidates {L.height}, after A filters {C.height}, capped out {C.height - keep.height}, ADDS {keep.height}',
      {c: (n, f'{n / nS[c] * 1e4:.1f}/10k S1') for c, n in keep.group_by('country').len().iter_rows()})
D = pl.concat([A.select('s1_id', 'cand_id'), keep.select('s1_id', 'cand_id')])
assert D['cand_id'].n_unique() == D.height
print('A pairs', A.height, '-> A + adds', D.height)
