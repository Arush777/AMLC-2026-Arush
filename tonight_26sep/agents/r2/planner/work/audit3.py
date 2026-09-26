import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(80)
H='/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'
U = pl.read_parquet(f'{W}/fr_union.parquet').join(pl.read_parquet(f'{W}/fr_union_pat.parquet'), on=['s1_id','cand_id'])
ch = pl.read_parquet(f'{H}/heur/out/F6_changes.parquet')
print(ch.group_by('rule','act').len())
r3 = ch.filter(pl.col('rule')=='R3_samaddr_catswap').select('s1_id','cand_id').join(U, on=['s1_id','cand_id'], how='left')
print('R3 pairs', r3.height, 'v2 selects', r3['v2'].mean(), 'F3', r3['F3'].mean(), 'nl', r3['nl'].mean(), 'A1', r3['A1'].mean(), 'A0', r3['A0'].mean(), 'S0', r3['S0'].mean(), 'C0', r3['C0'].mean(), 'V0', r3['V0'].mean())
print(r3.select(pl.col('p_v2').quantile(q).alias(f'p_v2_q{q}') for q in [0.1,0.25,0.5,0.75,0.9]))
print(r3.select(pl.col('lg_q35').quantile(q).alias(f'lg_q{q}') for q in [0.1,0.25,0.5,0.75,0.9]))
r4 = ch.filter(pl.col('rule')=='R4_unique_emptyaddr').select('s1_id','cand_id').join(U, on=['s1_id','cand_id'], how='left')
print('R4 adds', r4.height, 'in union', r4['F6'].is_not_null().sum(), 'v2', r4['v2'].mean(), 'A1', r4['A1'].mean(), 'A0', r4['A0'].mean())
