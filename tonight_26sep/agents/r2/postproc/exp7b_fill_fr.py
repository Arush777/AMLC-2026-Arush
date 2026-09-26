"""France (label-free): how the FILL pattern is treated by each system. Pattern = same exact address, added name-core words only
from {et, fils, and, associes, cie, services}, >= 1 added, <= 1 dropped (planner's definition)."""
import sys, polars as pl, numpy as np
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
W = '/home/arush/amlc_ws'
FILL = ['et', 'fils', 'and', 'associes', 'cie', 'services']
cols = ['entity_id', 'name_core', 'addr_street_number', 'addr_street', 'addr_city']
S1T = pl.read_parquet(f'{W}/blocks/norm/t1.parquet', columns=cols + ['country']).filter(pl.col('country') == 'france').drop('country')
VT = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=cols + ['country']).filter(pl.col('country') == 'france').drop('country') for t in ('t2', 't3')])
tok = lambda c: pl.col(c).fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element() != ''))
def describe(pairs):
    a = S1T.select(pl.col('entity_id').alias('s1_id'), tok('name_core').alias('t1'), pl.col('addr_street_number').alias('n1'), pl.col('addr_street').alias('st1'), pl.col('addr_city').alias('ci1'))
    b = VT.select(pl.col('entity_id').alias('cand_id'), tok('name_core').alias('t2'), pl.col('addr_street_number').alias('n2'), pl.col('addr_street').alias('st2'), pl.col('addr_city').alias('ci2'))
    d = pairs.join(a, on='s1_id', how='left').join(b, on='cand_id', how='left')
    d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'))
    same = ((pl.col('st1') == pl.col('st2')) & (pl.col('ci1') == pl.col('ci2')) & (pl.col('n1') == pl.col('n2')) & (pl.col('st1').fill_null('') != '')).fill_null(False)
    return d.with_columns((same & (pl.col('add').list.len() >= 1) & (pl.col('drop').list.len() <= 1) & pl.col('add').list.eval(pl.element().is_in(FILL)).list.all()).fill_null(False).alias('fill'))
C = pl.read_parquet(f'{W}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id', 'cand_id', 'cal', 'selected'])
f6 = pl.read_parquet(f'{W}/heur/sel_F6.parquet').select('s1_id', 'cand_id').with_columns(pl.lit(True).alias('f6'))
U = C.join(f6, on=['s1_id', 'cand_id'], how='full', coalesce=True).with_columns(pl.col('f6').fill_null(False), pl.col('selected').fill_null(False))
D = describe(U.select('s1_id', 'cand_id')); U = U.with_columns(D['fill'])
x = U.filter('fill')
f6v = f6.select('cand_id').unique()
print(f'France FILL-pattern pairs in (our candidates U F6 selected): {x.height:,}; ours selects {x["selected"].sum():,} ({x["selected"].mean():.3f}); F6 selects {x["f6"].sum():,} ({x["f6"].mean():.3f}); in our candidates {x["cal"].is_not_null().sum():,}')
ours_only = x.filter(pl.col('selected') & ~pl.col('f6'))
print(f'  ours-only {ours_only.height:,} (vendor unused by F6: {ours_only.join(f6v, on="cand_id", how="anti").height:,}); F6-only {x.filter(~pl.col("selected") & pl.col("f6")).height:,}; both {x.filter(pl.col("selected") & pl.col("f6")).height:,}')
print('  our cal p of ours-only: quantiles', [round(float(ours_only['cal'].quantile(q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)])
fa = pl.read_parquet(f'{W}/heur/out/fill_adds.parquet')
print(f'  planner fill_adds {fa.height:,}; in my ours-only set {fa.join(ours_only, on=["s1_id", "cand_id"], how="semi").height:,}')
# which F6-side reason: is the vendor's best F6 reranker candidate this S1? (bgerr_full, US/IN reranker on raw text)
ce = pl.read_parquet('/home/arush/amlc_ws/agents/r2/postproc/data/f6_ce_bgerr_full.parquet').filter(pl.col('country') == 'France')
ce = ce.with_columns(pl.col('ce').rank('ordinal', descending=True).over('cand_id').alias('rk'), (pl.col('ce').exp() / (pl.col('ce').exp().sum().over('cand_id') + 1.0)).alias('pnull'))
y = fa.join(ce.select('s1_id', 'cand_id', 'rk', 'pnull'), on=['s1_id', 'cand_id'], how='left')
print(f'  fill adds in F6 candidate lists: {y["rk"].is_not_null().sum():,}; bgerr rank-1 {(y["rk"] == 1).sum():,}; bgerr softmax-with-null p quantiles', [round(float(y['pnull'].quantile(q) or np.nan), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9)])
w = ours_only.with_columns(pl.col('cand_id').alias('v')).join(D.select('s1_id', 'cand_id', 'add'), on=['s1_id', 'cand_id']).select(pl.col('add').list.sort().list.join(' ').alias('a')).group_by('a').len().sort('len', descending=True).head(10)
print(w)
