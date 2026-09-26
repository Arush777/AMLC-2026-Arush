"""1/k pool tie-breakers on train labels: empty-address vendor whose name core is shared by k S1 of its country.
Candidate signals: legal form equality, raw-name exact match, casing pattern."""
import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
pl.Config.set_tbl_cols(16); pl.Config.set_tbl_width_chars(230); pl.Config.set_tbl_rows(40)
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'
def vi(c): return pl.col(c).str.slice(1, 1).cast(pl.Int64) * 10_000_000_000 + pl.col(c).str.slice(3).cast(pl.Int64)
def s1i(c): return pl.col(c).str.slice(3).cast(pl.Int64)
s1 = pl.read_parquet(f'{H}/blocks/norm/s1.parquet', columns=['entity_id','country','name_core','name_legal','raw_name']).with_columns(s1=s1i('entity_id')).drop('entity_id')
vs = pl.concat([pl.read_parquet(f'{H}/blocks/norm/{t}.parquet', columns=['entity_id','country','name_core','name_legal','raw_name','raw_address']) for t in ('s2','s3')])
vs = vs.filter(pl.col('raw_address').fill_null('').str.strip_chars()=='').with_columns(v=vi('entity_id')).drop('entity_id','raw_address')
kc = s1.group_by('country','name_core').len().rename({'len':'k'})
vs = vs.join(kc, on=['country','name_core']).filter((pl.col('k')>=2) & (pl.col('k')<=6))
gt = pl.read_parquet(f'{H}/f2/data/pairs.parquet').select(s1=s1i('a'), v=vi('b'))
vs = vs.join(gt.rename({'s1':'s1true'}), on='v', how='left')
c = vs.join(s1.rename({'name_legal':'s_legal','raw_name':'s_raw'}), on=['country','name_core'])
c = c.with_columns((pl.col('s1')==pl.col('s1true')).fill_null(False).alias('y'),
                   ((pl.col('name_legal').fill_null('')==pl.col('s_legal').fill_null('')) ).alias('legal_eq'),
                   (pl.col('raw_name').str.to_lowercase().str.replace_all(r'[^a-z0-9]','')==pl.col('s_raw').str.to_lowercase().str.replace_all(r'[^a-z0-9]','')).alias('raw_eq'))
has = c.group_by('v').agg(pl.col('y').any().alias('has_parent'))
c = c.join(has, on='v').filter('has_parent')
g = c.group_by('v').agg(pl.col('legal_eq').sum().alias('n_legal_eq'), pl.col('raw_eq').sum().alias('n_raw_eq'), pl.len().alias('kk'),
                        pl.col('y').filter(pl.col('legal_eq')).any().alias('parent_legal_eq'), pl.col('y').filter(pl.col('raw_eq')).any().alias('parent_raw_eq'),
                        pl.col('name_legal').first().alias('v_legal'))
print('pool vendors with a parent among the k identical-core S1 (train):', g.height)
print('vendor has a legal form:', (g['v_legal'].fill_null('')!='').mean())
for key, par in [('n_legal_eq','parent_legal_eq'), ('n_raw_eq','parent_raw_eq')]:
    t = g.group_by(pl.col(key).clip(0,3).alias(key)).agg(pl.len().alias('vendors'), pl.col(par).mean().round(3).alias('P(parent among matching S1)')).sort(key)
    print(t)
u = g.filter(pl.col('n_legal_eq')==1)
print('exactly one legal-form match: vendors', u.height, ' share of pool', round(u.height/g.height,3), ' P(parent = that S1)', round(u['parent_legal_eq'].mean(),3))
u2 = g.filter(pl.col('n_raw_eq')==1)
print('exactly one raw-name match:   vendors', u2.height, ' share', round(u2.height/g.height,3), ' P(parent = that S1)', round(u2['parent_raw_eq'].mean(),3))
# ---- unconditional precision (all pool vendors, incl. those with no parent among the k) and model uptake
g_all = vs.join(s1.rename({'name_legal':'s_legal','raw_name':'s_raw'}), on=['country','name_core']).with_columns(
    (pl.col('s1')==pl.col('s1true')).fill_null(False).alias('y'), (pl.col('name_legal').fill_null('')==pl.col('s_legal').fill_null('')).alias('legal_eq'))
cnt = g_all.group_by('v').agg(pl.col('legal_eq').sum().alias('n_leq'), (pl.col('name_legal').first().fill_null('')!='').alias('v_has_legal'))
pick = g_all.join(cnt, on='v').filter((pl.col('n_leq')==1) & pl.col('legal_eq'))
print('\nALL pool vendors (k 2-6, empty address):', cnt.height, '; with exactly one legal-form match:', pick.height, '; P(true) of that pair:', round(pick['y'].mean(),3))
print(pick.group_by('country').agg(pl.len(), pl.col('y').mean().round(3)))
print('by vendor-has-legal-form:', pick.group_by('v_has_legal').agg(pl.len(), pl.col('y').mean().round(3)).rows())
pick.select('s1','v','y','country').write_parquet(f'{W}/pool_legal_pick_train.parquet')
# model uptake on the v2 OOF universe
o = pl.read_parquet(f'{H}/fv2/runs/v2/oof.parquet', columns=['s1_id','cand_id','label','cal']).with_columns(s1=s1i('s1_id'), v=vi('cand_id'))

sys_path = '/home/arush/amlc_ws/agents/ideas/candidates_scratch'
import sys, numpy as np; sys.path.insert(0, sys_path)
from decode_np import decode_arrays
codes, uniq = np.unique(o['s1'].to_numpy(), return_inverse=True)
r = decode_arrays(uniq, o['cal'].to_numpy().astype(np.float64), n_jobs=8)
o = o.with_columns(sel=pl.Series(r.selected))
m = pick.join(o.select('s1','v','cal','sel','label'), on=['s1','v'])
print('\npicks present in the v2 OOF universe:', m.height, ' model selects', round(m['sel'].mean(),3), ' median cal', round(m['cal'].median(),3), ' P(true)', round(m['label'].mean(),3))
print('picks NOT selected by the model: n', m.filter(~pl.col('sel')).height, ' P(true)', round(m.filter(~pl.col('sel'))['label'].mean(),3))
