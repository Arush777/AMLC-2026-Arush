"""EXP12: stacking check on usin_combo's labelled overlap O (F6 HOLD x our OOF, 30,106 S1): F6 vs F6+U1 vs F6+ADD(ours CE p>=0.98,
vendor unassigned) vs F6+U1+ADD, usin_combo's estimator (spread / lin at test exposure). U1 computed on F6's full HOLD V."""
import sys, numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import estimates, W_D_TEST
Hh = np.load('/home/arush/amlc_ws/agents/r2/postproc/data/H_s2s3.npy')
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))); sg = lambda z: 1 / (1 + np.exp(-z))
UW = '/home/arush/amlc_ws/agents/r2/usin_combo/work'; k = ['s1_id', 'cand_id']
V = pl.read_parquet('/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet', columns=['qi', 'di', 'src', 'p'])
V = V.join(pl.read_parquet(f'{UW}/f6_map_pool.parquet').select('qi', pl.col('entity_id').alias('cand_id')), on='qi').join(
    pl.read_parquet(f'{UW}/f6_map_s1.parquet').select('di', pl.col('entity_id').alias('s1_id')), on='di')
def decide(X, t=0.5, m=0.3):
    srt = X.sort(['qi', 'p'], descending=[False, True]).with_columns(pl.col('p').cum_count().over('qi').alias('_k'))
    best = srt.filter(pl.col('_k') == 1).join(srt.filter(pl.col('_k') == 2).select('qi', pl.col('p').alias('_p2')), on='qi', how='left')
    best = best.with_columns(pl.col('_p2').fill_null(0.0)).filter((pl.col('p') >= t) & (pl.col('p') - pl.col('_p2') >= m))
    best = best.with_columns(pl.col('p').rank('ordinal', descending=True).over(['di', 'src']).alias('_r'))
    return best.filter(((pl.col('src') == 2) & (pl.col('_r') <= 5)) | ((pl.col('src') == 3) & (pl.col('_r') <= 6))).select(k)
X = V.with_columns((pl.col('src') == 2).alias('is2'), (pl.col('p') >= 0.5).alias('conf'))
tot = X.group_by('di').agg(c2=(pl.col('conf') & pl.col('is2')).sum(), c3=(pl.col('conf') & ~pl.col('is2')).sum())
X = X.join(tot, on='di', how='left', maintain_order='left').with_columns(n2o=(pl.col('c2') - (pl.col('conf') & pl.col('is2')).cast(pl.UInt32)).clip(0, 4),
                                                                        n3o=(pl.col('c3') - (pl.col('conf') & ~pl.col('is2')).cast(pl.UInt32)).clip(0, 4))
n2 = X['n2o'].to_numpy().astype(int); n3 = X['n3o'].to_numpy().astype(int); s2 = X['is2'].to_numpy().astype(int)
g = np.log(Hh[n2 + s2, n3 + (1 - s2)] / Hh[n2, n3]); p = X['p'].to_numpy().astype(np.float64); unc = (p >= 0.03) & (p <= 0.97); w = p * unc; c0 = float((g * w).sum() / w.sum())
Vu = X.select('qi', 'di', 'src', 's1_id', 'cand_id').with_columns(pl.Series('p', np.where(unc, sg(lg(p) + 0.5 * (g - c0)), p)))
D0 = decide(V); D1 = decide(Vu)
T = pl.read_parquet(f'{UW}/O_pairs.parquet'); O = pl.read_parquet(f'{UW}/O_s1.parquet')
T = T.join(D0.with_columns(pl.lit(True).alias('d0')), on=k, how='left').join(D1.with_columns(pl.lit(True).alias('d1')), on=k, how='left').with_columns(
    pl.col('d0').fill_null(False), pl.col('d1').fill_null(False))
print('check: my F6 decisions == usin_combo sel_f6 on O:', int((T['d0'] == T['sel_f6']).sum()), 'of', T.height)
def add_rule(base_col):
    used = T.filter(pl.col(base_col)).select('cand_id').unique()
    a = T.filter(~pl.col(base_col) & (pl.col('p_ce') >= 0.98)).join(used, on='cand_id', how='anti').sort('p_ce', descending=True).unique('cand_id', keep='first')
    return T.join(a.select(k).with_columns(pl.lit(True).alias('_a')), on=k, how='left').with_columns((pl.col(base_col) | pl.col('_a').fill_null(False)).alias(base_col + '_add')).drop('_a')
T = add_rule('d0'); T = add_rule('d1')
W_O = {'US': 1323633 / 132363, 'India': 883188 / 88319}
def score(col):
    a = T.filter(pl.col(col)).group_by('s1_id').agg((pl.col('kind') == 'tp').sum().alias('tp'), (pl.col('kind') == 'xd').sum().alias('xd'), (pl.col('kind') == 'xo').sum().alias('xo'))
    P = O.join(a, on='s1_id', how='left').fill_null(0).sort('s1_id'); out = {}
    for c in ('US', 'India'):
        m = (P['country'] == c).to_numpy()
        out[c] = estimates(P['tp'].to_numpy()[m], P['xd'].to_numpy()[m], P['xo'].to_numpy()[m], P['n'].to_numpy()[m], W_O[c], W_D_TEST)
    return out
B = score('d0')
for col, nm in (('d1', 'F6 + U1'), ('d0_add', 'F6 + ADD(ce>=0.98)'), ('d1_add', 'F6 + U1 + ADD')):
    S = score(col)
    print(f'{nm:22s} pairs {T[col].sum():,} (F6 {T["d0"].sum():,}) | ' + ' | '.join(f'{c} spread {(S[c]["spread"] - B[c]["spread"]).mean():+.5f} lin {(S[c]["lin"] - B[c]["lin"]).mean():+.5f}' for c in ('US', 'India')), flush=True)
