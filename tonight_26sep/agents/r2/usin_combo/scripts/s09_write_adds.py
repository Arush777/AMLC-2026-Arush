"""Write ready US/IN change lists: pairs to ADD on top of F6's US/IN rows (our CE test cal >= t, vendor not assigned by F6
anywhere, one S1 per vendor = highest cal), and the full US/IN decision file (F6 US/IN rows + adds)."""
import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
OUT = '/home/arush/amlc_ws/agents/r2/usin_combo/out'
os.makedirs(OUT, exist_ok=True)
X = pl.read_parquet(f'{W}/test_usin_union.parquet')
f6 = X.filter(pl.col('sel_f6')).select('s1_id', 'cand_id', 'country')
for t in [float(a) for a in sys.argv[1:]]:
    A = X.filter(~pl.col('sel_f6') & (pl.col('cal') >= t) & pl.col('f6_owner').is_null()).sort('cal', descending=True).unique('cand_id', keep='first')
    A = A.select('s1_id', 'cand_id', 'country', 'cal').sort('s1_id', 'cand_id')
    A.write_csv(f'{OUT}/usin_add_ce_cal{t}.tsv', separator='\t')
    D = pl.concat([f6, A.select('s1_id', 'cand_id', 'country')])
    assert D['cand_id'].n_unique() == D.height
    D.select('s1_id', 'cand_id').sort('s1_id', 'cand_id').write_csv(f'{OUT}/usin_decisions_F6_plus_ce{t}.tsv', separator='\t')
    per = D.group_by('s1_id').agg(n2=pl.col('cand_id').str.starts_with('S2').sum(), n3=pl.col('cand_id').str.starts_with('S3').sum())
    print(t, 'adds', A.height, dict(A.group_by('country').len().iter_rows()), '| decisions', D.height,
          '| S1 over caps (S2>5 or S3>6):', per.filter((pl.col('n2') > 5) | (pl.col('n3') > 6)).height,
          '| S1 newly non-empty:', A.join(f6.select('s1_id').unique(), on='s1_id', how='anti')['s1_id'].n_unique())
