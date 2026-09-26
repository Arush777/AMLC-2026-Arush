"""Sanity checks on learners' L2 test file before building the ADD lists."""
import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
f = sys.argv[1] if len(sys.argv) > 1 else '/home/arush/amlc_ws/agents/r2/learners/usin_l2/test_LALLFR_ge095.parquet'
L = pl.read_parquet(f)
print('L2 test file', L.shape, L.columns, L.schema)
t1 = pl.read_csv('/home/arush/amlc_ws/raw/dataset/test/test_source1.tsv', separator='\t', quote_char=None, infer_schema=False,
                 columns=['entity_id', 'country']).rename({'entity_id': 's1_id'})
L = L.join(t1, on='s1_id', how='left')
print('country of rows:', dict(L.group_by('country').len().iter_rows()), '| dup pairs:', L.height - L.select('s1_id', 'cand_id').unique().height)
print('l2_cal quantiles:', [round(L['l2_cal'].quantile(q), 4) for q in (0.0, 0.1, 0.5, 0.9)], '| rows >= 0.98:', (L['l2_cal'] >= 0.98).sum())
U = pl.read_parquet(f'{W}/test_usin_union.parquet', columns=['s1_id', 'cand_id', 'cal', 'selected', 'sel_f6'])
J = L.join(U, on=['s1_id', 'cand_id'], how='left')
print('rows found in our CE test candidate table:', J['cal'].is_not_null().mean())
if 'l1_cal' in L.columns:
    print('spearman(l1_cal, CE cal):', J.filter(pl.col('cal').is_not_null()).select(pl.corr('l1_cal', 'cal', method='spearman')).item())
j98 = J.filter(pl.col('l2_cal') >= 0.98)
print('among l2>=0.98: F6-selected', j98['sel_f6'].fill_null(False).mean(), '| our CE decoder selected', j98['selected'].fill_null(False).mean(),
      '| CE cal>=0.98', (j98['cal'].fill_null(0) >= 0.98).mean())
# expected per-S1 L2-selected-ish mass vs OOF: rows >= 0.98 per S1 by country
nS = dict(t1.filter(pl.col('country').is_in(['US', 'India'])).group_by('country').len().iter_rows())
print('rows >= 0.98 per S1 (test):', {c: round(n / nS[c], 3) for c, n in j98.group_by('country').len().iter_rows()})
oof = pl.read_parquet(f'{W}/oof_LALLFR.parquet', columns=['s1_id', 'cal']).filter(pl.col('cal') >= 0.98).join(
    pl.read_csv('/home/arush/amlc_ws/raw/dataset/train/train_source1.tsv', separator='\t', quote_char=None, infer_schema=False,
                columns=['entity_id', 'country']).rename({'entity_id': 's1_id'}), on='s1_id')
print('rows >= 0.98 per S1 (OOF 300k: US 179,790 / IN 120,210):', {c: round(n / {'US': 179790, 'India': 120210}[c], 3) for c, n in oof.group_by('country').len().iter_rows()})
