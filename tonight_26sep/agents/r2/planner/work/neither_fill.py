import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from pat import describe
from load_fr import load
pl.Config.set_tbl_cols(16); pl.Config.set_tbl_width_chars(240); pl.Config.set_tbl_rows(40); pl.Config.set_fmt_str_lengths(50)
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'; S=f'{H}/agents/ideas/france_route_scratch'
FR = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
d = load(f'{W}/subs/matching_results_F6_R14_KA_fill_dev.tsv')
cur = d.with_columns(pl.col('m').fill_null('').str.split(',')).explode('m').filter(pl.col('m')!='').rename({'m':'cand_id'}).select('s1_id','cand_id').join(FR, on='s1_id')
w50 = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id','cand_id','cal','selected'])
c6 = pl.read_parquet(f'{W}/f6_cands_fr.parquet')
C = pl.concat([w50.select('s1_id','cand_id'), c6]).unique()
D = describe(C)
FILL = ['et','fils','and','associes','cie','services','developpement']
t2 = pl.concat([pl.read_parquet(f'{S}/fr_{t}.parquet', columns=['entity_id','raw_name']) for t in ('t2','t3')]).rename({'entity_id':'cand_id','raw_name':'vraw'})
x = D.filter((pl.col('acell')=='a_same') & (pl.col('n_add')>=1) & pl.col('add').list.eval(pl.element().is_in(FILL)).list.all() & (pl.col('n_drop')<=1) & (pl.col('n_common')>=1))
x = x.join(cur.with_columns(pl.lit(True).alias('in_cur')), on=['s1_id','cand_id'], how='left').with_columns(pl.col('in_cur').fill_null(False))
x = x.join(w50.select('s1_id','cand_id','cal'), on=['s1_id','cand_id'], how='left')
taken = cur.select('cand_id').unique().with_columns(pl.lit(True).alias('v_taken'))
x = x.join(taken, on='cand_id', how='left').with_columns(pl.col('v_taken').fill_null(False))
x = x.join(t2, on='cand_id').with_columns((pl.col('t2').list.first() == pl.col('add').list.first()).fill_null(False).alias('prefix'), (pl.col('vraw')==pl.col('vraw').str.to_lowercase()).alias('lower'))
print('same-address filler/dev additions (all candidates):', x.height, ' in current #1 France:', x['in_cur'].sum())
y = x.filter(~pl.col('in_cur'))
print(y.group_by('v_taken').agg(pl.len(), pl.col('prefix').mean().round(3), pl.col('lower').mean().round(4), pl.col('cal').median().alias('p_v2_med'), pl.col('cal').is_null().mean().round(3).alias('not_in_w50')))
z = y.filter(~pl.col('v_taken') & ~pl.col('prefix') & ~pl.col('lower'))
# ambiguity: how many S1 at the same address contain the vendor's non-filler tokens
print('free, appended, not lowercase:', z.height, ' S1s:', z['s1_id'].n_unique(), ' vendors:', z['cand_id'].n_unique())
print(z.select(pl.col('cal').quantile(q).alias(f'q{q}') for q in [0.1,0.25,0.5,0.75,0.9]))
z.select('s1_id','cand_id','cal').write_parquet(f'{W}/neither_fill_candidates.parquet')
