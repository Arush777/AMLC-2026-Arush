"""Label-free recipe test: words the generator adds WITH house-number shifts (decoy vocabulary) vs added at the same
address only (true-noise filler). Validate the shift/same ratio -> P(true | same address) relation on US/IN train labels,
then apply to France."""
import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, sys, numpy as np
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from pat import describe
pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(230); pl.Config.set_tbl_rows(80)
H='/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'
# ---- train (US/IN), all candidates with cal > 0.001 (label-free ratio computed on ALL candidate pairs, like France)
t = pl.read_parquet(f'{W}/train_addword.parquet').filter(pl.col('add').list.len().is_between(1, 2))
t = t.with_columns(pl.col('add').list.sort().list.join('+').alias('w'))
g = t.group_by('country', 'w').agg((pl.col('acell') == 'same_addr').sum().alias('n_same'), (pl.col('acell') == 'same_st_othernum').sum().alias('n_shift'),
                                  pl.col('label').filter(pl.col('acell') == 'same_addr').mean().alias('p_true_same'),
                                  pl.col('label').filter(pl.col('acell') == 'same_st_othernum').mean().alias('p_true_shift'))
g = g.filter(pl.col('n_same') >= 30).with_columns((pl.col('n_shift') / pl.col('n_same')).alias('ratio')).sort('n_same', descending=True)
print('TRAIN (labels): ratio = n(same street, other number)/n(same address) among candidate pairs, by added word')
print(g.head(40))
g.write_parquet(f'{W}/recipe_train.parquet')
for c in ['us', 'india']:
    x = g.filter(pl.col('country') == c)
    for lo, hi in [(0, 0.3), (0.3, 1), (1, 2), (2, 1000)]:
        y = x.filter(pl.col('ratio').is_between(lo, hi, closed='left'))
        if y.height: print(f'  {c} ratio in [{lo},{hi}): words {y.height}, same-address pairs {y["n_same"].sum()}, weighted P(true|same addr) {(y["p_true_same"]*y["n_same"]).sum()/y["n_same"].sum():.3f}')
# ---- France
C = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id','cand_id','cal','selected']).filter(pl.col('cal') > 0.001)
D = describe(C)
U = pl.read_parquet(f'{W}/fr_union.parquet').select('s1_id','cand_id','F6','A0','C0')
D = D.join(U, on=['s1_id','cand_id'], how='left').with_columns([pl.col(c).fill_null(False) for c in ['F6','A0','C0']])
x = D.filter(pl.col('n_add').is_between(1, 2)).with_columns(pl.col('add').list.sort().list.join('+').alias('w'))
f = x.group_by('w').agg((pl.col('acell') == 'a_same').sum().alias('n_same'), (pl.col('acell') == 'a_st_othernum').sum().alias('n_shift'),
                        pl.col('selected').filter(pl.col('acell') == 'a_same').mean().alias('v2_same'), pl.col('F6').filter(pl.col('acell') == 'a_same').mean().alias('F6_same'),
                        (pl.col('selected') & ~pl.col('F6') & (pl.col('acell') == 'a_same')).sum().alias('v2only_same'),
                        (pl.col('F6') & ~pl.col('selected') & (pl.col('acell') == 'a_same')).sum().alias('F6only_same'),
                        (pl.col('F6') & pl.col('selected') & (pl.col('acell') == 'a_same')).sum().alias('both_same'))
f = f.filter(pl.col('n_same') >= 200).with_columns((pl.col('n_shift') / pl.col('n_same')).alias('ratio')).sort('n_same', descending=True)
print('\nFRANCE (label-free): same ratio, plus how v2 and F6 treat same-address additions of the word')
print(f.head(45))
f.write_parquet(f'{W}/recipe_fr.parquet')
