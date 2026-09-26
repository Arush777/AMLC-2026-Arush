"""Size-biased prior for the 1/k pool: an empty-address vendor whose name core is shared by k S1 of its country.
Hypothesis: P(parent = A) ∝ (number of A's OTHER true vendors) + 1, because each true vendor is address-less w.p. ~4.4%.
Test on train labels (GT counts as a stand-in for the model's matched-vendor count)."""
import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, numpy as np
pl.Config.set_tbl_cols(14); pl.Config.set_tbl_width_chars(230); pl.Config.set_tbl_rows(40)
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'
def vi(c): return pl.col(c).str.slice(1, 1).cast(pl.Int64) * 10_000_000_000 + pl.col(c).str.slice(3).cast(pl.Int64)
def s1i(c): return pl.col(c).str.slice(3).cast(pl.Int64)
VA = pl.read_parquet(f'{W}/ven_train_attr.parquet')
SA = pl.read_parquet(f'{W}/s1_train_attr.parquet')
cty = pl.read_parquet('/home/arush/amlc_ws/agents/ideas/candidates_scratch/s1_country_int.parquet')
SA = SA.join(cty, on='s1')
GT = pl.read_parquet(f'{H}/f2/data/pairs.parquet').select(s1=s1i('a'), v=vi('b')).join(VA.select('v','noaddr'), on='v')
m = GT.group_by('s1').agg(pl.len().alias('k_true'), (~pl.col('noaddr')).sum().alias('m_addr'))
pool = VA.filter(pl.col('noaddr') & (pl.col('k_core') >= 2) & (pl.col('k_core') <= 6)).select('v','country','v_core','k_core','s1true')
# candidate S1s = all S1 of the country with the identical core
cand = pool.join(SA.rename({'s_core':'v_core'}), on=['v_core','country']).join(m, on='s1', how='left').with_columns(pl.col('k_true').fill_null(0), pl.col('m_addr').fill_null(0))
cand = cand.with_columns((pl.col('s1') == pl.col('s1true')).alias('y'),
                         (pl.col('m_addr') - (pl.col('s1') == pl.col('s1true')).cast(pl.Int64) * 0).alias('m'))   # m_addr excludes the address-less pool vendor itself
# restrict to pool vendors that are true for one of the candidates (the question is WHICH S1)
g = cand.group_by('v').agg(pl.col('y').any().alias('has'), pl.len().alias('kk'))
cand = cand.join(g.filter('has'), on='v')
rng = np.random.default_rng(0)
cand = cand.with_columns(pl.Series('u', rng.random(cand.height)))
cand = cand.with_columns(pl.col('m').rank('ordinal', descending=True).over('v').alias('r_m'),
                         (pl.col('m') + 1).alias('w')).with_columns((pl.col('w') / pl.col('w').sum().over('v')).alias('p_prior'))
top = cand.sort(['v','m','u'], descending=[False, True, True]).group_by('v', maintain_order=True).first()
print('pool vendors that are true for one of the k identical-name S1 (train):', top.height)
print(top.group_by('kk').agg(pl.len().alias('vendors'), pl.col('y').mean().round(3).alias('P(parent = S1 with most other vendors)'), (1/pl.col('kk').first()).round(3).alias('random')).sort('kk'))
# calibration of the size-biased prior
cand = cand.with_columns(pl.col('p_prior').cut([0.2,0.4,0.5,0.6,0.7,0.8,0.9]).alias('b'))
print(cand.group_by('b').agg(pl.len(), pl.col('y').mean().round(3).alias('P(true)'), pl.col('p_prior').mean().round(3).alias('mean prior')).sort('b'))
# margin view: top m minus second m
sec = cand.sort(['v','m'], descending=[False, True]).group_by('v', maintain_order=True).agg(pl.col('m').get(0).alias('m1'), pl.col('m').get(1).alias('m2'), pl.col('y').get(0).alias('y1'), pl.len().alias('kk'))
print(sec.with_columns((pl.col('m1')-pl.col('m2')).clip(0,5).alias('gap')).group_by('kk','gap').agg(pl.len(), pl.col('y1').mean().round(3).alias('P(top true)')).filter(pl.col('kk')<=3).sort('kk','gap'))
