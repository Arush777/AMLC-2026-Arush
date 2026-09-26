"""EXP1 (India rehearsal, real labels): reproduce the members, then decoders on the blend probabilities:
S1-centric exact expected-F0.5 (+ one parent) vs F6's vendor rule (t, m, caps) vs union / intersection;
each also under a test-like decoy density (orphan vendors duplicated w.p. 0.89)."""
import sys, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I

t0 = time.time()
d = I.load('india')
print(f'India rows {d.height:,}  S1 {d["s1_id"].n_unique():,}  [{time.time()-t0:.0f}s]', flush=True)
for tag, dd in (('train density', d), ('test-like decoys (orphans x1.89)', I.orphan_sim(d))):
    print(f'\n===== {tag}: rows {dd.height:,}', flush=True)
    ev = I.evaluator(dd)
    is2 = dd['is2'].to_numpy()
    res = {}
    for col in ('p_q35', 'p_strip', 'p_nollm', 'p_blend'):
        p = dd[col].to_numpy().astype(np.float64)
        sel, ef = ev.decode(p)
        res[col] = (sel, I.report(ev, sel, f'S1-centric E[F0.5] + one-parent on {col}'))
    base_sel, base = res['p_blend']
    p = dd['p_blend'].to_numpy().astype(np.float64)
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        for m in (0.0, 0.1, 0.3, 0.5):
            sel = I.vendor_rule(ev, p, t, m, is2=is2)
            I.report(ev, sel, f'vendor rule blend t={t} m={m} caps 5/6', base)
    for t, m in ((0.5, 0.3), (0.5, 0.0), (0.7, 0.3), (0.4, 0.1)):
        v = I.vendor_rule(ev, p, t, m, is2=is2)
        u = I.H.one_parent_mask(base_sel | v, ev.cand_codes, p)
        I.report(ev, u, f'union S1-centric | vendor(t={t},m={m})', base)
        I.report(ev, base_sel & v, f'intersection S1-centric & vendor(t={t},m={m})', base)
print(f'done [{time.time()-t0:.0f}s]')
