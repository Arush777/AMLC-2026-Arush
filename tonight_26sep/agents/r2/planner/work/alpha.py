import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from pat import describe
pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(230); pl.Config.set_tbl_rows(80)
H='/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'
C = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id','cand_id','cal','selected'])
D = describe(C)
x = D.filter(pl.col('n_add') >= 1).with_columns(pl.col('add').list.sort().list.join('+').alias('w'))
words = ['participations','holding','distribution','international','developpement','france','groupe','et+fils','and+associes','and+fils','cie','services']
for w in words:
    y = x.filter(pl.col('add').list.contains(w.split('+')[0]) if '+' not in w else (pl.col('w') == w))
    n_same = y.filter(pl.col('acell') == 'a_same').height; n_shift = y.filter(pl.col('acell') == 'a_st_othernum').height
    n_same1 = y.filter((pl.col('acell') == 'a_same') & (pl.col('n_drop') == 0)).height
    print(f'{w:16s} any-candidate pairs containing the added word: same-address {n_same:7,d} (no drop {n_same1:6,d})  same-street-other-number {n_shift:7,d}  alpha=same/shift {n_same / max(n_shift,1):.3f}')
