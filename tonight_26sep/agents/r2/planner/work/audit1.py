import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from pat import describe
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(80)
U = pl.read_parquet('/home/arush/amlc_ws/agents/r2/planner/work/fr_union.parquet')
U = U.with_columns(pl.when(pl.col('F6') & pl.col('F3')).then(pl.lit('both')).when(pl.col('F6') & ~pl.col('in_w50')).then(pl.lit('F6only_noW50'))
    .when(pl.col('F6')).then(pl.lit('F6only_W50')).when(pl.col('F3')).then(pl.lit('F3only')).otherwise(pl.lit('neither')).alias('cls'))
D = describe(U.select('s1_id','cand_id','cls','A1','A0','v2','p_v2','lg_q35'))
D.select('s1_id','cand_id','cls','ncell','acell','k_core','core_eq','same_addr','noaddr','add_decoy','add_dual','delta','n_add','n_drop','n_common').write_parquet('/home/arush/amlc_ws/agents/r2/planner/work/fr_union_pat.parquet')
tab = D.group_by('cls','ncell').len().pivot(on='cls', index='ncell', values='len').fill_null(0)
cols = ['both','F6only_W50','F6only_noW50','F3only','neither']
tab = tab.with_columns([(pl.col(c)/pl.col(c).sum()).round(3).alias(c) for c in cols]).sort('ncell'); print(tab.select(['ncell']+cols))
tab = D.group_by('cls','acell').len().pivot(on='cls', index='acell', values='len').fill_null(0)
tab = tab.with_columns([(pl.col(c)/pl.col(c).sum()).round(3).alias(c) for c in cols]).sort('acell'); print(tab.select(['acell']+cols))
print(D.group_by('cls').agg(pl.len(), pl.col('noaddr').mean(), (pl.col('k_core')>=2).mean().alias('core_shared'), pl.col('add_decoy').mean(), pl.col('add_dual').mean(), pl.col('A1').mean(), pl.col('A0').mean()).sort('cls'))
# the F6-only outside w50: cross-tab
print(D.filter(pl.col('cls')=='F6only_noW50').group_by('ncell','acell').agg(pl.len(), pl.col('A1').mean().alias('A1'), pl.col('A0').mean().alias('A0')).sort('len', descending=True).head(20))
