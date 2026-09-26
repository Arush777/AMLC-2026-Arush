"""Frame + evaluator for rules ON TOP OF f6plus arm A (final HYBRID as deployed on test: non-zone vendors keep F6's rule (0.5, 0.3) on
F6 p; zone vendors (Qwen-scored) re-decided on combiner p `pnew` with (t, m) = (0.65, 0.4); caps 5/6 jointly), in A's universe
(F6 P2 IDX). Labelled overlap O = HOLD ∩ our 300k OOF. Visible FP events: D_v in the universe x 3.774, other-S1 HOLD records x
(test S1 / HOLD S1). 'spread' estimator."""
import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
TA, MA = 0.65, 0.4
s1m = pl.read_parquet(f'{W}/f6_map_s1.parquet')
pm = pl.read_parquet(f'{W}/f6_map_pool.parquet')
Y = pl.read_parquet('/home/arush/amlc_ws/agents/r2/f6plus/work/hold_A_final_Y.parquet')   # qi, di, src, p (F6), pnew (zone pairs)
zq = Y.filter(pl.col('pnew').is_not_null()).select('qi').unique()


def decide_m(P, t, m, cap2=10**6, cap3=10**6):
    srt = P.sort(['qi', 'p'], descending=[False, True]).with_columns(pl.col('p').cum_count().over('qi').alias('_k'))
    b = srt.filter(pl.col('_k') == 1).join(srt.filter(pl.col('_k') == 2).select('qi', pl.col('p').alias('_p2')), on='qi', how='left').with_columns(
        pl.col('_p2').fill_null(0.0))
    return b.filter((pl.col('p') >= t) & (pl.col('p') - pl.col('_p2') >= m)).select('qi', 'di', 'src', 'p')


def caps(D):
    D = D.with_columns(pl.col('p').rank('ordinal', descending=True).over(['di', 'src']).alias('_r'))
    return D.filter(((pl.col('src') == 2) & (pl.col('_r') <= 5)) | ((pl.col('src') == 3) & (pl.col('_r') <= 6))).select('qi', 'di')


Yn = Y.join(zq, on='qi', how='anti').select('qi', 'di', 'src', 'p')
Yz = Y.join(zq, on='qi', how='semi').select('qi', 'di', 'src', pl.col('pnew').fill_null(0.0).alias('p'))
dA = caps(pl.concat([decide_m(Yn, 0.5, 0.3), decide_m(Yz, TA, MA)]))
dF = caps(decide_m(Y.select('qi', 'di', 'src', 'p'), 0.5, 0.3))
idm = lambda d: d.join(pm.select('qi', pl.col('entity_id').alias('cand_id')), on='qi').join(s1m.select('di', pl.col('entity_id').alias('s1_id')), on='di').select('s1_id', 'cand_id')
dA, dF = idm(dA), idm(dF)
# per-pair A p (hybrid decision score) for O pairs: pnew for zone pairs, F6 p otherwise
pA = pl.concat([Yn.with_columns(pl.lit(False).alias('zone')), Yz.with_columns(pl.lit(True).alias('zone'))])
pA = pA.join(pm.select('qi', pl.col('entity_id').alias('cand_id')), on='qi').join(s1m.select('di', pl.col('entity_id').alias('s1_id')), on='di').select(
    's1_id', 'cand_id', pl.col('p').alias('pA'), 'zone')
vis = Y.select('qi').unique().join(pm.select('qi', pl.col('entity_id').alias('cand_id'), 'grp'), on='qi').select('cand_id', 'grp')
_cols = pl.read_parquet_schema(f'{W}/O_pairs.parquet').names() if hasattr(pl, 'read_parquet_schema') else None
T = pl.read_parquet(f'{W}/O_pairs.parquet')
T = T.select([c for c in T.columns if c in ('s1_id', 'cand_id', 'true_s1', 'country', 'pnull', 'ce2') or c.startswith('p_') or c.startswith('sel_')]).drop('p_f6', 'sel_f6')
O = pl.read_parquet(f'{W}/O_s1.parquet')
T = T.join(dF.with_columns(pl.lit(True).alias('sF')), on=['s1_id', 'cand_id'], how='left').join(
    dA.with_columns(pl.lit(True).alias('sA')), on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('sF').fill_null(False), pl.col('sA').fill_null(False))
T = T.join(vis, on='cand_id', how='left').join(pA, on=['s1_id', 'cand_id'], how='left')
T = T.with_columns(pl.when(pl.col('true_s1') == pl.col('s1_id')).then(pl.lit('tp')).when(pl.col('grp') == 'D_v').then(pl.lit('xd'))
                   .when(pl.col('grp') == 'HOLD').then(pl.lit('xo')).otherwise(pl.lit('inv')).alias('kind'))
T = T.join(dF.select('cand_id', pl.col('s1_id').alias('ownF')), on='cand_id', how='left').join(dA.select('cand_id', pl.col('s1_id').alias('ownA')), on='cand_id', how='left')
T = T.with_columns(pl.col('cand_id').str.slice(0, 2).alias('vsrc'))
assert pl.concat([dF, dA]).unique().join(O.select('s1_id'), on='s1_id').join(T.select('s1_id', 'cand_id'), on=['s1_id', 'cand_id'], how='anti').height == 0
W_OI = {'US': 663106 / 132363, 'India': 809986 / 88319}
A_S1 = T.filter(pl.col('sA')).select('s1_id').unique()['s1_id'].implode()


def F(sel):
    a = T.filter(sel).group_by('s1_id').agg((pl.col('kind') == 'tp').sum().alias('tp'), (pl.col('kind') == 'xd').sum().alias('xd'),
                                            (pl.col('kind') == 'xo').sum().alias('xo'))
    P = O.join(a, on='s1_id', how='left').fill_null(0).sort('s1_id')
    out = {}
    for c in ('US', 'India'):
        Q = P.filter(pl.col('country') == c)
        tp, xd, xo, n = (Q[k].to_numpy().astype(float) for k in ('tp', 'xd', 'xo', 'n'))
        x = xd + xo; wx = W_D_TEST * xd + W_OI[c] * xo
        f0 = f05(tp, 0 * tp, n); fo = f05(tp, x, n)
        out[c] = f0 - np.where(x > 0, wx / np.maximum(x, 1e-9), 0) * (f0 - fo)
    return out


BASE_A = F(pl.col('sA'))


def rule(name, sel, base=None, nb=300, show=True):
    base = BASE_A if base is None else base
    new = F(sel); r = {'rule': name}
    for c in ('US', 'India'):
        d = new[c] - base[c]; rng = np.random.default_rng(0)
        r[c] = d.mean(); r[f'se_{c}'] = float(np.std([d[rng.integers(0, len(d), len(d))].mean() for _ in range(nb)]))
    ch = T.filter(sel != pl.col('sA'))
    r['changed'] = dict(ch.group_by(pl.when(pl.col('sA')).then(pl.lit('rm_')).otherwise(pl.lit('add_')) + pl.col('kind')).len().iter_rows())
    r['lb'] = 0.3827 * r['US'] + 0.4675 * r['India']
    if show:
        print(f"{name:60s} US {r['US']:+.5f} ({r['se_US']:.5f})  IN {r['India']:+.5f} ({r['se_India']:.5f})  LB {r['lb']:+.6f}  {r['changed']}", flush=True)
    return r
