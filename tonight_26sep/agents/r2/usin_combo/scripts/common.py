import os
os.environ.setdefault('POLARS_MAX_THREADS', '8')
import numpy as np, polars as pl
W = '/home/arush/amlc_ws/agents/r2/usin_combo/work'
W_D_TEST = 2.2930537 / (1.2151 * 0.5)   # F6's decoy weight: D_v (half of train orphans) -> test orphan density
W_D_TRAIN = 2.0                          # D_v -> full train orphan density


def f05(tp, fp, n):
    tp, fp, n = (np.asarray(x, float) for x in (tp, fp, n))
    npred = tp + fp
    with np.errstate(divide='ignore', invalid='ignore'):
        F = np.where(npred > 0, 1.25 * tp / np.maximum(1e-12, 1.25 * tp + 0.25 * (n - tp) + fp), 0.0)
    return np.where(n == 0, (npred == 0).astype(float), F)


def estimates(tp, xd, xo, n, w_o, w_d):
    """per-S1 F under: unw (restricted universe, no weights), lin (F6 v1: weighted counts in the same S1),
    spread (each observed FP event stands for w events on S1s with the same (tp, n) profile)"""
    tp, xd, xo, n = (np.asarray(x, float) for x in (tp, xd, xo, n))
    unw = f05(tp, xd + xo, n)
    lin = f05(tp, w_d * xd + w_o * xo, n)
    x = xd + xo
    wbar = np.where(x > 0, (w_d * xd + w_o * xo) / np.maximum(x, 1), 0.0)
    f0 = f05(tp, 0 * tp, n)
    spread = f0 - wbar * (f0 - unw)
    return {'unw': unw, 'lin': lin, 'spread': spread}
