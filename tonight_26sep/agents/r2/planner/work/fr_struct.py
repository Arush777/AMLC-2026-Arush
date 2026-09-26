import polars as pl, numpy as np
H = '/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'
FR = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
N = FR.height
names = ['F6','F3','A1','A0','S0','C0','V0','F6_R14','F6_R134','oursF3_R14','oursV2_R14','v3blend_R14','v3blend_f6op_R14']
P = {k: pl.read_parquet(f'{W}/fr/{k}.parquet').join(FR, on='s1_id') for k in names}
# extra: raw model selections
P['v2'] = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet').filter('selected').select('s1_id','cand_id')
P['v2nollm'] = pl.read_parquet(f'{H}/fv2/runs/v2_nollm/fr_pred/pair_probs.parquet').filter('selected').select('s1_id','cand_id')
P['v2strip'] = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred_strip/pair_probs.parquet').filter('selected').select('s1_id','cand_id')
P['v3blend'] = pl.read_parquet(f'{H}/heur/sel_v3_blend.parquet').select('s1_id','cand_id')
P['v3f6op'] = pl.read_parquet(f'{H}/heur/sel_v3_blend_f6op.parquet').select('s1_id','cand_id')
INV = np.array([0.0558, 0.054, 0.17, 0.2405, 0.2194, 0.1459, 0.0747, 0.029, 0.0085, 0.0019, 0.0002, 0.0]); INV/=INV.sum()
def hist(d):
    c = FR.join(d.group_by('s1_id').len(), on='s1_id', how='left').with_columns(pl.col('len').fill_null(0))['len'].to_numpy()
    h = np.bincount(np.minimum(c, 11), minlength=12)/N
    return h
F6 = P['F6']
def agree(X, R):
    # macro F0.5 of X treating R as truth (as extrapolate.py)
    nx = X.group_by('s1_id').len().rename({'len':'nx'}); ny = R.group_by('s1_id').len().rename({'len':'ny'})
    tp = X.join(R, on=['s1_id','cand_id']).group_by('s1_id').len().rename({'len':'tp'})
    d = FR.join(nx, on='s1_id', how='left').join(ny, on='s1_id', how='left').join(tp, on='s1_id', how='left').fill_null(0)
    a = np.where(d['ny']==0, (d['nx']==0).cast(float), np.where(d['tp']==0, 0.0, 1.25*d['tp']/(d['nx']+0.25*d['ny'])))
    return a.mean()
rows = []
for k, d in P.items():
    h = hist(d); tv = 0.5*np.abs(h-INV).sum()
    inter = d.join(F6, on=['s1_id','cand_id']).height
    s1x = set(d['s1_id'].to_list())
    # S1-level difference with F6
    dd = pl.concat([d.with_columns(pl.lit(1).alias('x')), F6.with_columns(pl.lit(2).alias('x'))]).group_by('s1_id','cand_id').agg(pl.col('x').sum())
    g = dd.group_by('s1_id').agg((pl.col('x')==1).sum().alias('xo'), (pl.col('x')==2).sum().alias('fo'), (pl.col('x')==3).sum().alias('both'))
    g = g.filter((pl.col('xo')>0)|(pl.col('fo')>0))
    add_only = g.filter((pl.col('xo')>0)&(pl.col('fo')==0)).height; rem_only = g.filter((pl.col('xo')==0)&(pl.col('fo')>0)).height
    mixed = g.filter((pl.col('xo')>0)&(pl.col('fo')>0)).height
    x_empty_f_not = g.filter((pl.col('xo')==0)&(pl.col('both')==0)).height   # X predicts empty, F6 non-empty
    f_empty_x_not = g.filter((pl.col('fo')==0)&(pl.col('both')==0)).height
    rows.append(dict(file=k, pairs=d.height, per_s1=round(d.height/N,4), empty=round(h[0],4), k1=round(h[1],4), k2=round(h[2],4), k3=round(h[3],4), k4=round(h[4],4), k5=round(h[5],4), k6p=round(h[6:].sum(),4), tv_inv=round(tv,4),
                     agreeF6=round(agree(d, F6),5), inter=inter, x_only=d.height-inter, f6_only=F6.height-inter, s1_diff=g.height, s1_add_only=add_only, s1_rem_only=rem_only, s1_mixed=mixed, x_empty=x_empty_f_not, f6_empty=f_empty_x_not))
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(300); pl.Config.set_tbl_rows(40)
T = pl.DataFrame(rows); print(T); T.write_csv(f'{W}/fr_struct.csv')
print('invariant', np.round(INV,4))
# pairwise agreement matrix among main France systems
keys = ['F6','F3','v2','v2nollm','v3blend','v3f6op','A1','A0']
M = np.zeros((len(keys), len(keys)))
for i,a in enumerate(keys):
    for j,b in enumerate(keys):
        M[i,j] = agree(P[a], P[b])
print(pl.DataFrame({'X\\truth': keys, **{b: np.round(M[:,j],4) for j,b in enumerate(keys)}}))
