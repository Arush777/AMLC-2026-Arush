"""U1 set-context prior on F6's US/IN HOLD probabilities, decided with F6's own rule (t 0.5, m 0.3), P2 protocol (eb; IDX and FULL).
Cells per HOLD S1 from F6's own confident pairs (p >= 0.5) by source; centring constant = p-weighted mean offset over uncertain
rows (0.03 <= p <= 0.97) of the same table (label-free)."""
import sys, os, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import p2_f6plus as p2
Hh = np.load('/home/arush/amlc_ws/agents/r2/postproc/data/H_s2s3.npy')
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))); sg = lambda z: 1 / (1 + np.exp(-z))
t0 = time.time()
V = pl.read_parquet('/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet')
for idx in (True, False):
    E = p2.Evaluator(V, idx=idx)
    X = E.Vx.with_columns((pl.col('src') == 2).alias('is2'), (pl.col('p') >= 0.5).alias('conf'))
    tot = X.group_by('di').agg(c2=(pl.col('conf') & pl.col('is2')).sum(), c3=(pl.col('conf') & ~pl.col('is2')).sum())
    X = X.join(tot, on='di', how='left', maintain_order='left').with_columns(
        n2o=(pl.col('c2') - (pl.col('conf') & pl.col('is2')).cast(pl.UInt32)).clip(0, 4),
        n3o=(pl.col('c3') - (pl.col('conf') & ~pl.col('is2')).cast(pl.UInt32)).clip(0, 4))
    n2 = X['n2o'].to_numpy().astype(int); n3 = X['n3o'].to_numpy().astype(int); s2 = X['is2'].to_numpy().astype(int)
    g = np.log(Hh[n2 + s2, n3 + (1 - s2)] / Hh[n2, n3]); p = X['p'].to_numpy().astype(np.float64)
    unc = (p >= 0.03) & (p <= 0.97); w = p * unc; c0 = float((g * w).sum() / w.sum())
    r0 = E.evaluate_D(p2.decide_m(E.Vx, 0.5, 0.3))
    print(f'\n== {"IDX" if idx else "FULL"}: c0 {c0:.4f}; uncertain rows {unc.sum():,}; F6 rule: ' + ', '.join(f'{h}_{c} {r0[(h, c)]:.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India', 'mix')), flush=True)
    for sc in (0.25, 0.5, 1.0):
        pp = np.where(unc, sg(lg(p) + sc * (g - c0)), p)
        Y = X.select('qi', 'di', 'src', 'label', 'grp').with_columns(pl.Series('p', pp))
        for t, m in ((0.5, 0.3),):
            r = E.evaluate_D(p2.decide_m(Y, t, m))
            print(f'  U1 x{sc} rule ({t},{m}): ' + ', '.join(f'{h}_{c} {r[(h, c)] - r0[(h, c)]:+.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India', 'mix')), f'[{time.time()-t0:.0f}s]', flush=True)
