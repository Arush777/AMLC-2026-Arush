"""Marginal value of our ADD rule on top of f6plus's combiner A, on the labelled overlap O, in combiner A's universe
(= F6 P2 IDX universe: S1 index shrunk to test size, D_v lookalikes whose target S1 was removed are dropped).
Visible FP events: D_v in the universe (x W_D = 3.774) and HOLD records of other S1 (x w_o = test S1 / HOLD S1 per country)."""
import sys, zlib
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
A_FILE = sys.argv[1] if len(sys.argv) > 1 else '/home/arush/amlc_ws/agents/r2/f6plus/work/hold_newp_A.parquet'
TA, MA = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.65, 0.4)
s1m = pl.read_parquet(f'{W}/f6_map_s1.parquet')
pm = pl.read_parquet(f'{W}/f6_map_pool.parquet')
V = pl.read_parquet('/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet', columns=['qi', 'di', 'src', 'label', 'p'])
A = pl.read_parquet(A_FILE).rename({'p': 'pA'})
VA = V.join(A, on=['qi', 'di'])            # A universe rows, with F6 p and A p
print('A universe rows', VA.height)


def decide(D, pcol, t, m):
    srt = D.sort(['qi', pcol], descending=[False, True]).with_columns(pl.col(pcol).cum_count().over('qi').alias('_k'))
    b = srt.filter(pl.col('_k') == 1).join(srt.filter(pl.col('_k') == 2).select('qi', pl.col(pcol).alias('_p2')), on='qi', how='left').with_columns(
        pl.col('_p2').fill_null(0.0))
    b = b.filter((pl.col(pcol) >= t) & (pl.col(pcol) - pl.col('_p2') >= m))
    b = b.with_columns(pl.col(pcol).rank('ordinal', descending=True).over(['di', 'src']).alias('_r'))
    b = b.filter(((pl.col('src') == 2) & (pl.col('_r') <= 5)) | ((pl.col('src') == 3) & (pl.col('_r') <= 6)))
    return b.select('qi', 'di')


dF = decide(VA, 'p', 0.5, 0.3); dA = decide(VA, 'pA', TA, MA)
idmap = lambda d: d.join(pm.select('qi', pl.col('entity_id').alias('cand_id')), on='qi').join(s1m.select('di', pl.col('entity_id').alias('s1_id')), on='di')
dF = idmap(dF).select('s1_id', 'cand_id'); dA = idmap(dA).select('s1_id', 'cand_id')
print('decisions F6(idx)', dF.height, 'A', dA.height)
vis_vendors = VA.select('qi').unique().join(pm.select('qi', pl.col('entity_id').alias('cand_id'), 'grp'), on='qi').select('cand_id', 'grp')
T = pl.read_parquet(f'{W}/O_pairs.parquet', columns=['s1_id', 'cand_id', 'true_s1', 'p_ce', 'p_llm', 'country'])
O = pl.read_parquet(f'{W}/O_s1.parquet')
T = T.join(dF.with_columns(pl.lit(True).alias('sF')), on=['s1_id', 'cand_id'], how='left').join(
    dA.with_columns(pl.lit(True).alias('sA')), on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('sF').fill_null(False), pl.col('sA').fill_null(False))
T = T.join(vis_vendors, on='cand_id', how='left')
T = T.with_columns(pl.when(pl.col('true_s1') == pl.col('s1_id')).then(pl.lit('tp')).when(pl.col('grp') == 'D_v').then(pl.lit('xd'))
                   .when(pl.col('grp') == 'HOLD').then(pl.lit('xo')).otherwise(pl.lit('inv')).alias('kind'))
T = T.join(dF.select('cand_id', pl.lit(True).alias('ownF')), on='cand_id', how='left').join(dA.select('cand_id', pl.lit(True).alias('ownA')), on='cand_id', how='left')
T = T.with_columns(pl.col('ownF').fill_null(False), pl.col('ownA').fill_null(False))
# selected pairs of O S1 outside our frame T? (F6/A decisions whose pair is not in T) -> must be none
miss = pl.concat([dF, dA]).unique().join(O.select('s1_id'), on='s1_id').join(T.select('s1_id', 'cand_id'), on=['s1_id', 'cand_id'], how='anti')
print('decisions on O missing from frame:', miss.height)
W_OI = {'US': 663106 / 132363, 'India': 809986 / 88319}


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


def delta(new, base, nb=300):
    r = {}
    for c in ('US', 'India'):
        d = new[c] - base[c]; rng = np.random.default_rng(0)
        r[c] = (d.mean(), float(np.std([d[rng.integers(0, len(d), len(d))].mean() for _ in range(nb)])))
    return r


bF, bA = F(pl.col('sF')), F(pl.col('sA'))
print('levels on O (vis spread, IDX universe): F6', {c: round(bF[c].mean(), 5) for c in bF}, '| A', {c: round(bA[c].mean(), 5) for c in bA})
d = delta(bA, bF); print(f'A vs F6 on O: US {d["US"][0]:+.5f} (se {d["US"][1]:.5f})  IN {d["India"][0]:+.5f} (se {d["India"][1]:.5f})')
f6s1 = T.filter(pl.col('sF')).select('s1_id').unique()['s1_id'].implode(); As1 = T.filter(pl.col('sA')).select('s1_id').unique()['s1_id'].implode()
for m in ('ce', 'llm'):
    for t in (0.95, 0.98, 0.99, 0.995):
        for nm, base_sel, own, bs, s1set in (('F6', 'sF', 'ownF', bF, f6s1), ('A', 'sA', 'ownA', bA, As1)):
            add = (pl.col(f'p_{m}') >= t) & ~pl.col(own) & ~pl.col(base_sel)
            for v, extra in (('', pl.lit(True)), ('_nonempty', pl.col('s1_id').is_in(s1set))):
                sel = pl.col(base_sel) | (add & extra)
                n_add = T.filter(add & extra).group_by('kind').len()
                d = delta(F(sel), bs)
                print(f'{nm}+ADD_{m}>={t}{v}: marginal US {d["US"][0]:+.5f} (se {d["US"][1]:.5f})  IN {d["India"][0]:+.5f} (se {d["India"][1]:.5f})  adds',
                      dict(n_add.iter_rows()))
