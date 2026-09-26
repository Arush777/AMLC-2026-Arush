"""U1 set-context prior on top of f6plus's combiner A (HOLD, cross-fitted p; zone records rescored, others keep F6 p), decided with
the combiner's TUNE-best rule (0.65, 0.4); f6plus protocol: P2 eb/IDX, scored S1 = HOLD minus S1s seen by the LLM in training."""
import sys, os, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import p2_f6plus as p2
Hh = np.load('/home/arush/amlc_ws/agents/r2/postproc/data/H_s2s3.npy')
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))); sg = lambda z: 1 / (1 + np.exp(-z))
t0 = time.time(); FW = '/home/arush/amlc_ws/agents/r2/f6plus/work'
NEWP = sys.argv[1] if len(sys.argv) > 1 else f'{FW}/hold_newp_A.parquet'
T, M = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.65, 0.4)
V = pl.read_parquet('/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet')
LLMTR = pl.read_parquet('/home/arush/amlc_ws/hf/hub/datasets--Arushhh--amlc-work/snapshots/266d3fe5981ccddabc980bb6f5048cb24493477f/ce/train_pairs.parquet').filter(pl.col('split') == 'train').head(500000)
s1m = pl.read_parquet(f'{FW}/s1train_map.parquet')
bad_di = s1m.join(LLMTR.select(pl.col('s1_id').alias('entity_id')).unique(), on='entity_id', how='semi').select('di')
scored = p2._HOLD.join(bad_di, on='di', how='anti')
E = p2.Evaluator(V, scored=scored)
A = pl.read_parquet(NEWP).rename({'p': 'pA'})
Y = E.Vx.join(A, on=['qi', 'di'], how='left')
print(f'scored S1 {scored.height:,}; Vx {E.Vx.height:,}; combiner rows matched {Y["pA"].is_not_null().sum():,} [{time.time()-t0:.0f}s]', flush=True)
Y = Y.with_columns(pl.col('pA').fill_null(pl.col('p')).alias('p')).drop('pA')
def u1(Y, sc):
    X = Y.with_columns((pl.col('src') == 2).alias('is2'), (pl.col('p') >= 0.5).alias('conf'))
    tot = X.group_by('di').agg(c2=(pl.col('conf') & pl.col('is2')).sum(), c3=(pl.col('conf') & ~pl.col('is2')).sum())
    X = X.join(tot, on='di', how='left', maintain_order='left').with_columns(
        n2o=(pl.col('c2') - (pl.col('conf') & pl.col('is2')).cast(pl.UInt32)).clip(0, 4), n3o=(pl.col('c3') - (pl.col('conf') & ~pl.col('is2')).cast(pl.UInt32)).clip(0, 4))
    n2 = X['n2o'].to_numpy().astype(int); n3 = X['n3o'].to_numpy().astype(int); s2 = X['is2'].to_numpy().astype(int)
    g = np.log(Hh[n2 + s2, n3 + (1 - s2)] / Hh[n2, n3]); p = X['p'].to_numpy().astype(np.float64)
    unc = (p >= 0.03) & (p <= 0.97); w = p * unc; c0 = float((g * w).sum() / w.sum())
    return X.select(Y.columns).with_columns(pl.Series('p', np.where(unc, sg(lg(p) + sc * (g - c0)), p))), c0
fmt = lambda r, r0: ', '.join(f'{h}_{c} {r[(h, c)] - r0[(h, c)]:+.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India', 'mix'))
r0 = E.evaluate_D(p2.decide_m(Y, T, M))
rf6 = E.evaluate_D(p2.decide_m(E.Vx, 0.5, 0.3))
print(f'combiner rule ({T},{M}): ' + ', '.join(f'{h}_{c} {r0[(h, c)]:.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India', 'mix')), flush=True)
print(f'F6 rule (0.5,0.3) same scored set: ' + ', '.join(f'{h}_{c} {rf6[(h, c)]:.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India', 'mix')), flush=True)
for sc in (0.25, 0.5, 0.75):
    Yu, c0 = u1(Y, sc)
    r = E.evaluate_D(p2.decide_m(Yu, T, M))
    print(f'  U1 x{sc} (c0 {c0:.3f}) rule ({T},{M}) vs combiner: {fmt(r, r0)} [{time.time()-t0:.0f}s]', flush=True)
    if sc == 0.5:
        best = None
        for t in (0.55, 0.6, 0.65, 0.7):
            for m in (0.2, 0.3, 0.4, 0.5):
                rr = E.evaluate_D(p2.decide_m(Yu, t, m))
                if best is None or rr[('TUNE', 'mix')] > best[2][('TUNE', 'mix')]: best = (t, m, rr)
        print(f'  U1 x0.5 with TUNE-best rule {best[:2]}: vs combiner at ({T},{M}): {fmt(best[2], r0)}', flush=True)
