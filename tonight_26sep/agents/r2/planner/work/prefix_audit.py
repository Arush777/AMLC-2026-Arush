"""Which single added words appear PREPENDED at the same address (decoy recipe) and does F6 / v2 accept them?"""
import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from pat import describe
pl.Config.set_tbl_cols(16); pl.Config.set_tbl_width_chars(240); pl.Config.set_tbl_rows(70)
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'
w50 = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id','cand_id','cal'])
c6 = pl.read_parquet(f'{W}/f6_cands_fr.parquet')
C = pl.concat([w50.select('s1_id','cand_id'), c6]).unique()
D = describe(C)
U = pl.read_parquet(f'{W}/fr_union.parquet').select('s1_id','cand_id','F6','v2')
x = D.filter((pl.col('n_add')==1) & (pl.col('n_drop')<=1) & (pl.col('n_common')>=1) & pl.col('acell').is_in(['a_same','a_st_othernum']))
x = x.join(U, on=['s1_id','cand_id'], how='left').with_columns(pl.col('F6').fill_null(False), pl.col('v2').fill_null(False))
x = x.with_columns(pl.col('add').list.first().alias('w'), (pl.col('t2').list.first() == pl.col('add').list.first()).alias('prefix'))
g = x.group_by('w').agg((pl.col('acell')=='a_same').sum().alias('n_same'), (pl.col('acell')=='a_st_othernum').sum().alias('n_shift'),
      pl.col('prefix').filter(pl.col('acell')=='a_same').mean().round(2).alias('prefix_same'),
      pl.col('F6').filter(pl.col('acell')=='a_same').sum().alias('F6_same'), pl.col('v2').filter(pl.col('acell')=='a_same').sum().alias('v2_same'),
      (pl.col('F6') & pl.col('prefix') & (pl.col('acell')=='a_same')).sum().alias('F6_same_prefixed'),
      (pl.col('F6') & (pl.col('acell')=='a_st_othernum')).sum().alias('F6_shift'))
g = g.with_columns((pl.col('n_same')/pl.col('n_shift').clip(1)).round(2).alias('alpha'))
print('words with the most F6-selected PREPENDED same-address additions:')
print(g.sort('F6_same_prefixed', descending=True).head(30))
print('total F6-selected prepended single-word same-address additions:', g['F6_same_prefixed'].sum())
