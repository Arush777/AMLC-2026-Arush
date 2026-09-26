"""Anatomy of the pairs the passing rule adds on O (L2 LALLFR >= 0.98, vendor unassigned by A, S1 non-empty in A):
categories and raw examples (TP and FP)."""
import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from onA import *
A = pl.col('sA'); un = pl.col('ownA').is_null(); ne = pl.col('s1_id').is_in(A_S1)
X = T.filter(~A & (pl.col('p_lallfr') >= 0.98) & un & ne).sort('p_lallfr', descending=True).unique('cand_id', keep='first')
cols = ['entity_id', 'raw_name', 'raw_address', 'name_core', 'name_has_indic_script', 'addr_street_number']
s1 = pl.read_parquet('/home/arush/amlc_ws/blocks/norm/s1.parquet', columns=cols).join(X.select(pl.col('s1_id').alias('entity_id')).unique(), on='entity_id')
vv = pl.concat([pl.read_parquet(f'/home/arush/amlc_ws/blocks/norm/{t}.parquet', columns=cols).join(X.select(pl.col('cand_id').alias('entity_id')), on='entity_id') for t in ('s2', 's3')])
X = X.join(s1.rename({c: f's_{c}' for c in cols if c != 'entity_id'}).rename({'entity_id': 's1_id'}), on='s1_id').join(
    vv.rename({c: f'v_{c}' for c in cols if c != 'entity_id'}).rename({'entity_id': 'cand_id'}), on='cand_id')
X = X.with_columns((pl.col('v_raw_address').is_null() | (pl.col('v_raw_address').str.strip_chars() == '')).alias('v_addr_empty'),
                   (pl.col('s_name_core') == pl.col('v_name_core')).alias('same_core'),
                   pl.col('v_name_has_indic_script').alias('v_indic'),
                   (pl.col('s_addr_street_number') == pl.col('v_addr_street_number')).alias('same_num'),
                   pl.col('pA').fill_null(-1).alias('pA_'), pl.col('zone').fill_null(False).alias('zone_'))
print('adds on O:', X.height, dict(X.group_by('kind').len().iter_rows()))
for c in ('country', 'v_addr_empty', 'same_core', 'v_indic', 'same_num', 'zone_'):
    print(c, X.group_by(c).agg(pl.len(), (pl.col('kind') == 'tp').mean().round(3).alias('tp_rate')).sort(c).rows())
print('A decision score of added pairs (pA; -1 = pair not in A universe):', X.select(pl.col('pA_').cut([-0.5, 0.01, 0.1, 0.3, 0.5, 0.65])).to_series().value_counts().sort('pA_').rows())
pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(60); pl.Config.set_tbl_rows(40)
print(X.filter(pl.col('kind') != 'tp').select('country', 'kind', pl.col('p_lallfr').round(4), 's_raw_name', 's_raw_address', 'v_raw_name', 'v_raw_address'))
print(X.filter(pl.col('kind') == 'tp').sample(12, seed=1).select('country', pl.col('p_lallfr').round(4), pl.col('pA_').round(3), 's_raw_name', 's_raw_address', 'v_raw_name', 'v_raw_address'))
X.write_parquet(f'{W}/O_adds_l2_onA.parquet')
