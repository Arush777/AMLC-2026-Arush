import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(80)
H='/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'
U = pl.read_parquet(f'{W}/fr_union.parquet').join(pl.read_parquet(f'{W}/fr_union_pat.parquet'), on=['s1_id','cand_id'])
f6v = U.filter('F6').select('cand_id').unique()
x = U.filter(pl.col('v2') & ~pl.col('F6')).with_columns(pl.col('cand_id').is_in(f6v['cand_id'].implode()).alias('vendor_taken_by_F6'))
print('v2-only pairs', x.height, ' vendor assigned by F6 to another S1:', x['vendor_taken_by_F6'].sum())
clean = (~pl.col('add_decoy') & ~pl.col('add_dual') & ~pl.col('acell').is_in(['a_st_othernum']))
x = x.with_columns(clean.alias('clean'))
print(x.group_by('vendor_taken_by_F6','clean').agg(pl.len(), pl.col('p_v2').median(), pl.col('A0').mean(), pl.col('A1').mean(), pl.col('S0').mean()).sort('vendor_taken_by_F6','clean'))
free = x.filter(~pl.col('vendor_taken_by_F6'))
print(free.group_by('ncell','acell','clean').agg(pl.len(), pl.col('p_v2').median().alias('p'), pl.col('A0').mean().alias('A0'), pl.col('A1').mean().alias('A1'), pl.col('S0').mean().alias('S0'), pl.col('C0').mean().alias('C0')).sort('len', descending=True).head(20))
# S1 context of free adds: how many S1 are F6-empty
f6s1 = U.filter('F6').select('s1_id').unique()
print('free adds into F6-empty S1:', free.filter(~pl.col('s1_id').is_in(f6s1['s1_id'].implode())).height, ' S1s:', free.filter(~pl.col('s1_id').is_in(f6s1['s1_id'].implode()))['s1_id'].n_unique())
