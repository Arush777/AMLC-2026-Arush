"""Recipe-class audit of ALL France candidate pairs (w50 U F6 candidates): selection counts of F6 / v2 / F3 per class."""
import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from pat import describe
pl.Config.set_tbl_cols(16); pl.Config.set_tbl_width_chars(240); pl.Config.set_tbl_rows(60)
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'
FILL = ['et','fils','and','associes','cie','services','frs']
MIX = ['france','groupe','developpement']
DEC = ['participations','holding','distribution','international','snc']
w50 = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id','cand_id','cal','selected'])
c6 = pl.read_parquet(f'{W}/f6_cands_fr.parquet')
C = pl.concat([w50.select('s1_id','cand_id'), c6]).unique()
U = pl.read_parquet(f'{W}/fr_union.parquet').select('s1_id','cand_id','F6','F3','v2','A0','A1')
D = describe(C).join(U, on=['s1_id','cand_id'], how='left').join(w50.select('s1_id','cand_id','cal'), on=['s1_id','cand_id'], how='left')
D = D.with_columns([pl.col(c).fill_null(False) for c in ['F6','F3','v2','A0','A1']])
allin = lambda S: pl.col('add').list.eval(pl.element().is_in(S)).list.all()
anyin = lambda S: pl.col('add').list.eval(pl.element().is_in(S)).list.any()
near = (pl.col('n_add') <= 2) & (pl.col('n_drop') <= 1) & (pl.col('n_common') >= 1)
cls = (pl.when(~near).then(pl.lit('z_other_name'))
       .when(pl.col('n_add') == 0).then(pl.lit('0_no_add'))
       .when(anyin(DEC)).then(pl.lit('3_decoyword'))
       .when(allin(FILL)).then(pl.lit('1_filler'))
       .when(allin(FILL + MIX)).then(pl.lit('2_mixword'))
       .otherwise(pl.lit('4_otherword')))
D = D.with_columns(cls.alias('rc'))
g = D.group_by('rc', 'acell').agg(pl.len().alias('cands'), pl.col('F6').sum().alias('F6'), pl.col('v2').sum().alias('v2'), pl.col('F3').sum().alias('F3'),
                                  (pl.col('F6') & ~pl.col('v2')).sum().alias('F6only'), (pl.col('v2') & ~pl.col('F6')).sum().alias('v2only'),
                                  (~pl.col('F6') & ~pl.col('v2')).sum().alias('neither'))
print(g.filter(pl.col('acell').is_in(['a_same','a_st_othernum','a_empty','a_city'])).sort('rc','acell'))
D.select('s1_id','cand_id','rc','acell','ncell','n_add','n_drop','F6','v2','cal').write_parquet(f'{W}/recipe_classes.parquet')
