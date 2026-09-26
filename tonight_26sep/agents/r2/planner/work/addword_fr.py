import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from pat import tables
pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(220); pl.Config.set_tbl_rows(70)
H='/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'
s1, ven = tables()
# France vendor/S1 token frequency ratio (label-free injected-word detector)
f1 = s1.select(pl.col('tok').explode().alias('w')).group_by('w').len().rename({'len':'n_s1'})
f2 = ven.select(pl.col('tok').explode().alias('w')).group_by('w').len().rename({'len':'n_v'})
fr = f2.join(f1, on='w', how='left').with_columns(pl.col('n_s1').fill_null(0)).with_columns(((pl.col('n_v')/1434993)/((pl.col('n_s1')+1)/259452)).alias('ratio'))
words = ['fils','cie','et','associes','france','groupe','holding','participations','distribution','international','developpement','services','compagnie','ets','societe','club','ecole']
print(fr.filter(pl.col('w').is_in(words)).sort('ratio', descending=True))
# train analog for specific words
t = pl.read_parquet(f'{W}/train_addword.parquet')
t = t.filter((pl.col('add').list.len()==1) & (pl.col('drop').list.len()<=1)).with_columns(pl.col('add').list.first().alias('w'), (pl.col('drop').list.len()==1).alias('with_drop'))
tw = ['sons','co','company','group','holdings','international','partners','trading','enterprises','associates','and','services','inc','llc','ltd','private','pvt','limited','corporation']
print(t.filter(pl.col('w').is_in(tw)).group_by('w','acell').agg(pl.len().alias('n'), pl.col('label').mean().round(3).alias('p_true')).pivot(on='acell', index='w', values=['n','p_true']).sort('w'))
# France: F6 vs v2 selection rates for same-address single-word additions by word
U = pl.read_parquet(f'{W}/fr_union.parquet').join(pl.read_parquet(f'{W}/fr_union_pat.parquet'), on=['s1_id','cand_id'])
from pat import describe
C = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id','cand_id','cal','selected']).filter(pl.col('cal')>0.001)
D = describe(C.select('s1_id','cand_id','cal','selected'))
D = D.join(U.select('s1_id','cand_id','F6','A0','A1','S0','C0'), on=['s1_id','cand_id'], how='left').with_columns([pl.col(c).fill_null(False) for c in ['F6','A0','A1','S0','C0']])
x = D.filter((pl.col('n_add')>=1) & (pl.col('n_add')<=2)).with_columns(pl.col('add').list.sort().list.join('+').alias('w'))
g = x.group_by('w','acell').agg(pl.len().alias('n'), pl.col('selected').mean().round(3).alias('v2'), pl.col('F6').mean().round(3).alias('F6'), pl.col('A0').mean().round(3).alias('A0'), pl.col('C0').mean().round(3).alias('C0'), pl.col('cal').mean().round(3).alias('p_v2'), (pl.col('n_drop')>0).mean().round(2).alias('drop'))
print(g.filter(pl.col('acell').is_in(['a_same','a_st_othernum','a_empty']) & (pl.col('n')>=300)).sort('n', descending=True).head(45))
