import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(80)
W = '/home/arush/amlc_ws/agents/r2/planner/work'
U = pl.read_parquet(f'{W}/fr_union.parquet').join(pl.read_parquet(f'{W}/fr_union_pat.parquet'), on=['s1_id','cand_id'])
# v2-only relative to F6 (v2 selects, F6 not)
x = U.filter(pl.col('v2') & ~pl.col('F6'))
print('v2-only pairs', x.height)
print(x.group_by('ncell','acell').agg(pl.len(), pl.col('p_v2').median().alias('p_med'), pl.col('lg_q35').median().alias('lg_med'), pl.col('A1').mean().alias('A1'), pl.col('A0').mean().alias('A0'), pl.col('F3').mean().alias('F3'), pl.col('add_decoy').mean().alias('dec'), pl.col('add_dual').mean().alias('dual'), pl.col('in_c6').mean().alias('in_c6')).sort('len', descending=True).head(25))
y = U.filter(pl.col('F6') & ~pl.col('v2'))
print('F6-only (vs v2) pairs', y.height)
print(y.group_by('ncell','acell').agg(pl.len(), pl.col('in_w50').mean().alias('in_w50'), pl.col('p_v2').median().alias('p_med'), pl.col('lg_q35').median().alias('lg_med'), pl.col('A1').mean().alias('A1'), pl.col('A0').mean().alias('A0'), (pl.col('k_core')>=2).mean().alias('shared')).sort('len', descending=True).head(25))
