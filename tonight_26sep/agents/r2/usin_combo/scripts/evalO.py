"""Evaluate selections on the overlap O. sel: polars boolean expr/column over O_pairs rows."""
import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
T = pl.read_parquet(f'{W}/O_pairs.parquet')
O = pl.read_parquet(f'{W}/O_s1.parquet')
N_S1_C = {'US': 1323633, 'India': 883188}
N_HOLD_C = {'US': 132363, 'India': 88319}
W_O = {c: N_S1_C[c] / N_HOLD_C[c] for c in N_S1_C}


def per_s1(T, col):
    a = T.filter(pl.col(col)).group_by('s1_id').agg((pl.col('kind') == 'tp').sum().alias('tp'), (pl.col('kind') == 'xd').sum().alias('xd'),
                                                     (pl.col('kind') == 'xo').sum().alias('xo'), (pl.col('kind') == 'unobs').sum().alias('xu'))
    return O.join(a, on='s1_id', how='left').fill_null(0).sort('s1_id')


def score(T, col, w_d=W_D_TEST):
    P = per_s1(T, col)
    out = {}
    for c in ('US', 'India'):
        m = (P['country'] == c).to_numpy()
        e = estimates(P['tp'].to_numpy()[m], P['xd'].to_numpy()[m], P['xo'].to_numpy()[m], P['n'].to_numpy()[m], W_O[c], w_d)
        out[c] = e
    return P, out


def compare(T, cols, base='sel_f6', w_ds=(('test', W_D_TEST), ('train', W_D_TRAIN)), nboot=200, show=True):
    rows = []
    for wn, wd in w_ds:
        _, B = score(T, base, wd)
        for col in cols:
            _, S = score(T, col, wd)
            for c in ('US', 'India'):
                for est in ('unw', 'lin', 'spread'):
                    d = S[c][est] - B[c][est]
                    rng = np.random.default_rng(0)
                    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(nboot)] if nboot else [0]
                    rows.append({'rule': col, 'w': wn, 'country': c, 'est': est, 'F': S[c][est].mean(), 'base': B[c][est].mean(),
                                 'delta': d.mean(), 'se': float(np.std(bs)), 'n_changed_s1': int((d != 0).sum())})
    R = pl.DataFrame(rows)
    return R
