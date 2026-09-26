"""Rule evaluation on O with full FP accounting.
kinds: tp | xd (D_v orphan) | xm (D_mt orphan) | xo (HOLD record of another S1) | xe (ENC/MT record of another S1).
F6's selections can only contain tp/xd/xo (its HOLD universe = HOLD records + D_v); their FPs are weighted to test exposure
(xd x W_D_TEST, xo x W_O). Pairs ADDED from our model are observed in our full train universe; their FPs are weighted
orphans x R_ORPH (test/train orphan density) and other-S1 records x 1. Estimator: 'spread' (validated: closest to the true
full-universe F on O) and 'lin' (F6's v1 estimator, optimistic) for reference."""
import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
T = pl.read_parquet(f'{W}/O_pairs.parquet')
O = pl.read_parquet(f'{W}/O_s1.parquet')
pm = pl.read_parquet(f'{W}/f6_map_pool.parquet', columns=['entity_id', 'grp'])
T = T.drop('grp').join(pm.rename({'entity_id': 'cand_id'}), on='cand_id', how='left').with_columns(pl.col('grp').fill_null('ENC'))
T = T.with_columns(pl.when(pl.col('kind') == 'tp').then(pl.lit('tp')).when(pl.col('grp') == 'D_v').then(pl.lit('xd'))
                   .when(pl.col('grp') == 'D_mt').then(pl.lit('xm')).when(pl.col('grp') == 'HOLD').then(pl.lit('xo'))
                   .otherwise(pl.lit('xe')).alias('kind'))
N_S1_C = {'US': 1323633, 'India': 883188}; N_HOLD_C = {'US': 132363, 'India': 88319}
W_O = {c: N_S1_C[c] / N_HOLD_C[c] for c in N_S1_C}
R_ORPH = W_D_TEST / W_D_TRAIN   # 1.887


def per_s1(sel_f6_part, sel_add_part):
    """sel_*: boolean polars exprs. F6 part weighted as F6 universe; add part (disjoint from F6 part) as full universe."""
    X = T.with_columns(sel_f6_part.alias('_a'), (sel_add_part & ~sel_f6_part).alias('_b'))
    a = X.filter(pl.col('_a')).group_by('s1_id').agg((pl.col('kind') == 'tp').sum().alias('tpa'), (pl.col('kind') == 'xd').sum().alias('xda'),
                                                    (pl.col('kind') == 'xo').sum().alias('xoa'), pl.col('kind').is_in(['xm', 'xe']).sum().alias('bad'))
    b = X.filter(pl.col('_b')).group_by('s1_id').agg((pl.col('kind') == 'tp').sum().alias('tpb'),
                                                    (pl.col('kind') == 'xd').sum().alias('xdb'), (pl.col('kind') == 'xm').sum().alias('xmb'),
                                                    (pl.col('kind') == 'xo').sum().alias('xob'), (pl.col('kind') == 'xe').sum().alias('xeb'))
    P = O.join(a, on='s1_id', how='left').join(b, on='s1_id', how='left').fill_null(0).sort('s1_id')
    assert P['bad'].sum() == 0
    return P


def F_of(P, est='spread', vis='hyb'):
    out = {}
    for c in ('US', 'India'):
        Q = P.filter(pl.col('country') == c)
        tp = (Q['tpa'] + Q['tpb']).to_numpy().astype(float); n = Q['n'].to_numpy().astype(float)
        ev = [(Q['xda'].to_numpy(), W_D_TEST), (Q['xoa'].to_numpy(), W_O[c])]
        if vis == 'vis':      # added pairs seen through F6's universe only: D_v x W_D, HOLD records x W_O
            ev += [(Q['xdb'].to_numpy(), W_D_TEST), (Q['xob'].to_numpy(), W_O[c])]
        elif vis == 'hyb':    # all orphans (D_v + D_mt) at test density; other-S1 records via the HOLD sample x W_O
            ev += [(Q['xdb'].to_numpy() + Q['xmb'].to_numpy(), R_ORPH), (Q['xob'].to_numpy(), W_O[c])]
        else:                 # 'full': everything observed in our universe, other-S1 records x 1 (conservative: F6 owns most)
            ev += [(Q['xdb'].to_numpy() + Q['xmb'].to_numpy(), R_ORPH), (Q['xob'].to_numpy() + Q['xeb'].to_numpy(), 1.0)]
        x = sum(e[0] for e in ev).astype(float); wx = sum(e[0] * e[1] for e in ev).astype(float)
        if est == 'lin':
            out[c] = f05(tp, wx, n)
        else:
            f0 = f05(tp, 0 * tp, n); fo = f05(tp, x, n)
            wbar = np.where(x > 0, wx / np.maximum(x, 1e-9), 0.0)
            out[c] = f0 - wbar * (f0 - fo)
    return out


BASE = None


def run(name, sel_f6_part, sel_add_part=pl.lit(False), nboot=300, vises=('vis', 'hyb', 'full')):
    global BASE
    if BASE is None:
        BASE = {e: F_of(per_s1(pl.col('sel_f6'), pl.lit(False)), e, 'vis') for e in ('spread', 'lin')}
    P = per_s1(sel_f6_part, sel_add_part)
    res = {'rule': name, 'added': int(P['tpb'].sum() + P['xdb'].sum() + P['xmb'].sum() + P['xob'].sum() + P['xeb'].sum()),
           'tp': int(P['tpb'].sum()), 'xd': int(P['xdb'].sum()), 'xm': int(P['xmb'].sum()), 'xo': int(P['xob'].sum()), 'xe': int(P['xeb'].sum())}
    for vis in vises:
        for est in ('spread',) if vis != 'hyb' else ('spread', 'lin'):
            F = F_of(P, est, vis)
            for c in ('US', 'India'):
                d = F[c] - BASE[est][c]
                res[f'{c}_{vis}' + ('' if est == 'spread' else '_lin')] = d.mean()
                if est == 'spread' and vis in ('hyb', 'vis') and nboot:
                    rng = np.random.default_rng(0)
                    res[f'se_{c}' + ('' if vis == 'hyb' else '_vis')] = float(np.std([d[rng.integers(0, len(d), len(d))].mean() for _ in range(nboot)]))
    return res


def show(rows):
    R = pl.DataFrame(rows)
    cols = [c for c in R.columns if c not in ('rule',)]
    with pl.Config(tbl_rows=400, tbl_width_chars=400, tbl_cols=40, fmt_str_lengths=60):
        print(R.with_columns([pl.col(c).round(5) for c in cols if R[c].dtype == pl.Float64]))
    return R
