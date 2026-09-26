"""EXP6 robustness of the France recipe on the India rehearsal: S1-hash halves, veto grid, U1 scale grid."""
import sys, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I, exp2_lib as E2
t0 = time.time()
d0 = I.load('india')
for tag, d in (('train density', d0), ('test-like decoys', I.orphan_sim(d0))):
    ev = I.evaluator(d); is2 = d['is2'].to_numpy()
    half = (pl.Series(ev.s1_uni).hash(7) % 2).to_numpy()
    p = d['p_blend'].to_numpy().astype(np.float64)
    s0, _ = ev.decode(p); f0 = ev.score_mask(s0)
    print(f'\n===== {tag}: base {f0.mean():.5f} (H0 {f0[half == 0].mean():.5f}, H1 {f0[half == 1].mean():.5f})', flush=True)
    for sc in (0.25, 0.5, 0.75, 1.0):
        pu = E2.u1(d, 'p_blend', sc); su, _ = ev.decode(pu)
        for t, m in ((None, None), (0.6, 0.3), (0.7, 0.1), (0.7, 0.3), (0.7, 0.5), (0.75, 0.3), (0.8, 0.3)):
            if t is not None and sc not in (0.5,) and (t, m) != (0.7, 0.3): continue
            s = su if t is None else su & I.vendor_rule(ev, pu, t, m, is2=is2)
            f = ev.score_mask(s); dd = f - f0
            print(f'  U1 x{sc:<4} veto {str((t, m)):12s} dF {dd.mean():+.5f} (H0 {dd[half == 0].mean():+.5f}, H1 {dd[half == 1].mean():+.5f})', flush=True)
    for t, m in ((0.6, 0.3), (0.7, 0.3), (0.8, 0.3)):
        f = ev.score_mask(s0 & I.vendor_rule(ev, p, t, m, is2=is2)); dd = f - f0
        print(f'  veto only {str((t, m)):12s} dF {dd.mean():+.5f} (H0 {dd[half == 0].mean():+.5f}, H1 {dd[half == 1].mean():+.5f})', flush=True)
print(f'done [{time.time()-t0:.0f}s]')
