"""EXP2 (India rehearsal, real labels): on the blend probabilities
 (a) uniform logit shifts (conservative calibration for an unseen country / doubled decoys),
 (b) U1 set-context prior from the generator's (S2, S3) split of an S1's true matches (label-free: H from train gt;
     centring constant from the US OOF of the same recipe; 'fit' variant = per-cell offsets fitted on US OOF labels),
 (c) combinations with the vendor-rule intersection (t 0.7, m 0.3),
under train decoy density and under the test-like orphan simulation."""
import sys, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I
lg, sg = I.lg, I.sg
t0 = time.time()
W = I.W


def prep(df, pcol='p_blend'):
    df = df.with_columns(conf=pl.col(pcol) >= 0.5)
    tot = df.group_by('s1_id').agg(c2=(pl.col('conf') & pl.col('is2')).sum(), c3=(pl.col('conf') & ~pl.col('is2')).sum())
    df = df.join(tot, on='s1_id', how='left', maintain_order='left').with_columns(
        n2o=(pl.col('c2') - (pl.col('conf') & pl.col('is2')).cast(pl.UInt32)).clip(0, 4),
        n3o=(pl.col('c3') - (pl.col('conf') & ~pl.col('is2')).cast(pl.UInt32)).clip(0, 4))
    return df.with_columns(cell=pl.concat_str([pl.col('n2o').cast(pl.Utf8), pl.col('n3o').cast(pl.Utf8), pl.col('is2').cast(pl.Int8).cast(pl.Utf8)]),
                           unc=(pl.col(pcol) >= 0.03) & (pl.col(pcol) <= 0.97))


# generator histogram of (n2, n3) true matches per S1 (all train S1 incl. no-match)
pairs = pl.read_parquet(f'{W}/f2/data/pairs.parquet')
cnt = pairs.with_columns(is2=pl.col('b').str.starts_with('S2')).group_by('a').agg(n2=pl.col('is2').sum(), n3=(~pl.col('is2')).sum())
allS1 = pl.read_parquet(f'{W}/f2/data/folds.parquet', columns=['s1_id']).rename({'s1_id': 'a'})
cnt = allS1.join(cnt, on='a', how='left').fill_null(0)
Hh = np.zeros((16, 16))
for n2, n3, c in cnt.group_by('n2', 'n3').len().iter_rows():
    Hh[min(n2, 15), min(n3, 15)] += c
Hh = (Hh + 0.5) / Hh.sum()
np.save(f'{I.P}/data/H_s2s3.npy', Hh)


def gen_off(df):
    n2 = df['n2o'].to_numpy().astype(int); n3 = df['n3o'].to_numpy().astype(int); s2 = df['is2'].to_numpy().astype(int)
    return np.log(Hh[n2 + s2, n3 + (1 - s2)] / Hh[n2, n3])


def fit_offsets(df, pcol='p_blend'):
    off = {}
    for (c,), g in df.filter(pl.col('unc')).group_by(['cell']):
        z = lg(g[pcol].to_numpy().astype(float)); y = g['label'].to_numpy().astype(float)
        if len(y) < 100: continue
        lo, hi = -3.0, 3.0
        for _ in range(50):
            mid = (lo + hi) / 2
            if sg(z + mid).sum() > y.sum(): hi = mid
            else: lo = mid
        off[c] = (lo + hi) / 2
    return off


us = prep(I.load('us'))
ref = gen_off(us); w = us['p_blend'].to_numpy() * us['unc'].to_numpy(); c0 = float((ref * w).sum() / w.sum())
off_us = fit_offsets(us)
print(f'US OOF rows {us.height:,}; generator centring c0 {c0:.4f}; fitted cells {len(off_us)} [{time.time()-t0:.0f}s]', flush=True)
del us

d0 = I.load('india')
for tag, d in (('train density', d0), ('test-like decoys (orphans x1.89)', I.orphan_sim(d0))):
    d = prep(d)
    ev = I.evaluator(d); is2 = d['is2'].to_numpy()
    p = d['p_blend'].to_numpy().astype(np.float64); unc = d['unc'].to_numpy()
    print(f'\n===== {tag}: rows {d.height:,}', flush=True)
    sel0, _ = ev.decode(p); base = I.report(ev, sel0, 'blend S1-centric (base)')
    for s in (-0.25, -0.5, -0.64, -1.0):
        sel, _ = ev.decode(sg(lg(p) + s)); I.report(ev, sel, f'uniform logit shift {s}', base)
    g = gen_off(d)
    variants = {}
    for sc in (0.5, 1.0):
        variants[f'U1 generator prior x{sc}'] = np.where(unc, sg(lg(p) + sc * (g - c0)), p)
    dd = np.array([off_us.get(c, 0.0) for c in d['cell'].to_list()])
    variants['U1 cell offsets fitted on US OOF'] = np.where(unc, sg(lg(p) + dd), p)
    for k, pp in variants.items():
        sel, _ = ev.decode(pp); I.report(ev, sel, k, base)
        v = I.vendor_rule(ev, pp, 0.7, 0.3, is2=is2)
        I.report(ev, sel & v, k + ' & vendor(0.7,0.3)', base)
    v = I.vendor_rule(ev, p, 0.7, 0.3, is2=is2); I.report(ev, sel0 & v, 'base & vendor(0.7,0.3)', base)
print(f'done [{time.time()-t0:.0f}s]')
