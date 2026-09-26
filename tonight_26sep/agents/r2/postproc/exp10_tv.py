"""EXP10 label-free check (validation agent's Idea 3): TV distance between the model-implied per-S1 match-count histogram
(Poisson-binomial of candidate p's, averaged over S1) and the generator invariant (train k-histogram incl. 0) thinned by blocking
recall r. Checked on the India rehearsal (does the check agree with the labels for U1?) and then on France (v3blend p vs U1 p)."""
import sys, numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I, exp2_lib as E2
W = I.W; KMAX = 12
pairs = pl.read_parquet(f'{W}/f2/data/pairs.parquet'); allS1 = pl.read_parquet(f'{W}/f2/data/folds.parquet', columns=['s1_id'])
kk = allS1.join(pairs.group_by('a').len().rename({'a': 's1_id', 'len': 'k'}), on='s1_id', how='left').fill_null(0)['k'].to_numpy()
Hk = np.bincount(np.minimum(kk, KMAX), minlength=KMAX + 1) / len(kk)
from math import comb
def thin(H, r):
    out = np.zeros(KMAX + 1)
    for n, h in enumerate(H):
        for j in range(n + 1): out[j] += h * comb(n, j) * r ** j * (1 - r) ** (n - j)
    return out
def model_hist(s1_codes, p):
    order = np.argsort(s1_codes, kind='stable'); sc = s1_codes[order]; pp = p[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sc)) + 1]; cnt = np.diff(np.r_[starts, len(sc)])
    acc = np.zeros(KMAX + 1); nS = len(starts)
    for m in np.unique(cnt):
        ents = np.flatnonzero(cnt == m)
        idx = starts[ents][:, None] + np.arange(m)[None, :]
        P = pp[idx]
        dist = np.zeros((len(ents), KMAX + 2)); dist[:, 0] = 1.0
        for j in range(m):
            q = P[:, j][:, None]
            new = dist * (1 - q); new[:, 1:] += dist[:, :-1] * q
            new[:, KMAX] += new[:, KMAX + 1]; new[:, KMAX + 1] = 0
            dist = new
        acc += dist[:, :KMAX + 1].sum(0)
    return acc / nS
def tv(Q, r): return 0.5 * np.abs(Q - thin(Hk, r)).sum()
def report(tag, codes, p):
    Q = model_hist(codes, p)
    print(f'{tag:40s} TV r=0.98 {tv(Q, 0.98):.4f} | r=0.99 {tv(Q, 0.99):.4f} | r=0.995 {tv(Q, 0.995):.4f} | mean count {np.dot(np.arange(KMAX + 1), Q):.4f}', flush=True)
d = I.load('india'); ev = I.evaluator(d)
report('India blend p', ev.s1_codes, d['p_blend'].to_numpy().astype(np.float64))
report('India blend p + U1 x0.5', ev.s1_codes, E2.u1(d, 'p_blend', 0.5))
report('India q35 p', ev.s1_codes, d['p_q35'].to_numpy().astype(np.float64))
report('India q35 p + U1 x0.5', ev.s1_codes, E2.u1(d, 'p_q35', 0.5))
report('India no-LLM p', ev.s1_codes, d['p_nollm'].to_numpy().astype(np.float64))
lg, sg = I.lg, I.sg
A = pl.read_parquet(f'{W}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id', 'cand_id', 'cal']).rename({'cal': 'pa'})
B = pl.read_parquet(f'{W}/fv2/runs/v2_nollm/fr_pred/pair_probs.parquet', columns=['s1_id', 'cand_id', 'cal']).rename({'cal': 'pb'})
f = A.join(B, on=['s1_id', 'cand_id'])
f = f.with_columns(pl.Series('p', sg(0.8 * lg(f['pa'].to_numpy().astype(np.float64)) + 0.2 * lg(f['pb'].to_numpy().astype(np.float64)))))
codes, _ = I.H.factorize(f['s1_id'].to_numpy())
report('France v3blend p', codes, f['p'].to_numpy())
report('France v3blend p + U1 x0.5 (c0 -0.2319)', codes, E2.u1(f, 'p', 0.5, -0.2319))
report('France v2 LLM-member p', codes, f['pa'].to_numpy().astype(np.float64))
