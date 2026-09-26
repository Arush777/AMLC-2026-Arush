import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, numpy as np
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(60)
W = '/home/arush/amlc_ws/agents/r2/planner/work'
U = pl.read_parquet(f'{W}/fr_union.parquet')
U = U.with_columns(pl.when(pl.col('F6') & pl.col('F3')).then(pl.lit('both')).when(pl.col('F6')).then(pl.lit('F6only')).when(pl.col('F3')).then(pl.lit('F3only')).otherwise(pl.lit('neither')).alias('cls'),
                   (pl.col('A1').cast(int)+pl.col('A0').cast(int)+pl.col('S0').cast(int)+pl.col('C0').cast(int)+pl.col('V0').cast(int)).alias('old_votes'))
print(U.group_by('cls').agg(pl.len(), pl.col('in_w50').mean().alias('in_w50'), pl.col('p_v2').mean().alias('p_v2_mean'), pl.col('p_v2').median().alias('p_v2_med'),
      (pl.col('p_v2')>0.5).mean().alias('p_v2>0.5'), pl.col('lg_q35').median().alias('lg35_med'), (pl.col('lg_q35')>0).mean().alias('lg35>0'), pl.col('sim_ce').median().alias('ce_med'),
      pl.col('v2').mean().alias('v2sel'), pl.col('nl').mean().alias('nlsel'), pl.col('A1').mean().alias('A1'), pl.col('A0').mean().alias('A0'), pl.col('S0').mean().alias('S0'), pl.col('C0').mean().alias('C0'), pl.col('V0').mean().alias('V0'),
      pl.col('old_votes').mean().alias('old_votes')).sort('cls'))
# old-system votes distribution per class
print(U.filter(pl.col('cls')!='neither').group_by('cls','old_votes').len().pivot(on='old_votes', index='cls', values='len').sort('cls'))
# v2 p bands among F6-only and F3-only
U2 = U.with_columns(pl.col('p_v2').cut([0.01,0.1,0.3,0.5,0.7,0.9,0.99]).alias('band'))
print(U2.filter(pl.col('cls').is_in(['F6only','F3only'])).group_by('cls','band').agg(pl.len(), pl.col('A1').mean().alias('A1'), pl.col('old_votes').mean().alias('oldv')).sort('cls','band'))
