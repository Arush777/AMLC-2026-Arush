"""U1 set-context prior restricted to what exists on TEST: the combiner's p on ZONE records only; outside the zone only F6's
decisions (accepted flag). Counts per S1 = non-zone F6-accepted pairs + zone pairs with p >= 0.5 (by source); U1 x0.5 moves only
zone pairs with p in [0.03, 0.97]; zone records decided with rule (T, M); non-zone records keep F6's decision; caps 5 S2 / 6 S3
per S1 over the union (non-zone accepted pairs rank first).
  HOLD validation : python u1_zone.py hold [newp.parquet] [T M]
  TEST application: python u1_zone.py test <combiner_test_p.parquet (qi, di, p) for zone pairs> [T M]   -> sel/usin_u1_test.parquet"""
import sys, os, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
Hh = np.load('/home/arush/amlc_ws/agents/r2/postproc/data/H_s2s3.npy')
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))); sg = lambda z: 1 / (1 + np.exp(-z))
FW = '/home/arush/amlc_ws/agents/r2/f6plus/work'; P = '/home/arush/amlc_ws/agents/r2/postproc'
mode = sys.argv[1]
T, M = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.65, 0.4)
SCALE = float(os.environ.get('U1_SCALE', 0.5))
t0 = time.time()


def zone_of(X):
    """f6plus's zone: top-1 ce2_pnull in [0.001, 0.999) or (pn1 >= 0.3 and pn1 - pn2 < 0.5)."""
    t1 = X.filter(pl.col('ce2_rank') == 1).select('qi', pl.col('ce2_pnull').alias('pn1'))
    t2 = X.filter(pl.col('ce2_rank') == 2).select('qi', pl.col('ce2_pnull').alias('pn2'))
    Tq = t1.join(t2, on='qi', how='left').with_columns(pl.col('pn2').fill_null(0.0))
    return Tq.filter(((pl.col('pn1') >= 0.001) & (pl.col('pn1') < 0.999)) | ((pl.col('pn1') >= 0.3) & (pl.col('pn1') - pl.col('pn2') < 0.5))).select('qi')


def decide(Z, t, m):
    """rule on zone rows: per vendor best S1 with p >= t and p - p2 >= m (no caps here)."""
    srt = Z.sort(['qi', 'p'], descending=[False, True]).with_columns(pl.col('p').cum_count().over('qi').alias('_k'))
    best = srt.filter(pl.col('_k') == 1).join(srt.filter(pl.col('_k') == 2).select('qi', pl.col('p').alias('_p2')), on='qi', how='left')
    return best.with_columns(pl.col('_p2').fill_null(0.0)).filter((pl.col('p') >= t) & (pl.col('p') - pl.col('_p2') >= m)).drop('_k', '_p2')


def caps(D):
    D = D.with_columns(pl.col('p').rank('ordinal', descending=True).over(['di', 'src']).alias('_r'))
    return D.filter(((pl.col('src') == 2) & (pl.col('_r') <= 5)) | ((pl.col('src') == 3) & (pl.col('_r') <= 6))).drop('_r')


def run(A, nz_acc, scale):
    """A: zone pairs (qi, di, src, p); nz_acc: non-zone F6-accepted pairs (qi, di, src). Returns decisions (qi, di, src, p)."""
    if scale > 0:
        conf = pl.concat([nz_acc.select('di', 'src'), A.filter(pl.col('p') >= 0.5).select('di', 'src')])
        tot = conf.group_by('di').agg(c2=(pl.col('src') == 2).sum(), c3=(pl.col('src') == 3).sum())
        X = A.join(tot, on='di', how='left', maintain_order='left').with_columns(pl.col('c2').fill_null(0), pl.col('c3').fill_null(0),
                                                                                 (pl.col('src') == 2).alias('is2'), (pl.col('p') >= 0.5).alias('conf'))
        X = X.with_columns(n2o=(pl.col('c2') - (pl.col('conf') & pl.col('is2')).cast(pl.UInt32)).clip(0, 4),
                           n3o=(pl.col('c3') - (pl.col('conf') & ~pl.col('is2')).cast(pl.UInt32)).clip(0, 4))
        n2 = X['n2o'].to_numpy().astype(int); n3 = X['n3o'].to_numpy().astype(int); s2 = X['is2'].to_numpy().astype(int)
        g = np.log(Hh[n2 + s2, n3 + (1 - s2)] / Hh[n2, n3]); p = X['p'].to_numpy().astype(np.float64)
        unc = (p >= 0.03) & (p <= 0.97); w = p * unc; c0 = float((g * w).sum() / w.sum())
        A = X.select('qi', 'di', 'src').with_columns(pl.Series('p', np.where(unc, sg(lg(p) + scale * (g - c0)), p)))
        print(f'   U1 x{scale}: c0 {c0:.4f}, zone rows moved {int(unc.sum()):,}', flush=True)
    Dz = decide(A, T, M).select('qi', 'di', 'src', 'p')
    D = pl.concat([nz_acc.select('qi', 'di', 'src').with_columns(pl.lit(1.0).alias('p')), Dz])
    return caps(D)


if mode == 'hold':
    import p2_f6plus as p2
    NEWP = sys.argv[2] if len(sys.argv) > 2 else f'{FW}/hold_newp_A.parquet'
    V = pl.read_parquet('/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet')
    LLMTR = pl.read_parquet('/home/arush/amlc_ws/hf/hub/datasets--Arushhh--amlc-work/snapshots/266d3fe5981ccddabc980bb6f5048cb24493477f/ce/train_pairs.parquet').filter(pl.col('split') == 'train').head(500000)
    s1m = pl.read_parquet(f'{FW}/s1train_map.parquet')
    bad_di = s1m.join(LLMTR.select(pl.col('s1_id').alias('entity_id')).unique(), on='entity_id', how='semi').select('di')
    E = p2.Evaluator(V, scored=p2._HOLD.join(bad_di, on='di', how='anti'))
    XF = pl.read_parquet(f'{FW}/hold_V_ce.parquet', columns=['qi', 'di', 'ce2_rank', 'ce2_pnull'])
    zq = zone_of(XF)
    Y = E.Vx.join(pl.read_parquet(NEWP).rename({'p': 'pA'}), on=['qi', 'di'], how='left').with_columns(pl.col('pA').fill_null(pl.col('p')))
    f6acc = p2.decide_m(E.Vx, 0.5, 0.3).select('qi', 'di')
    inz = pl.col('qi').is_in(zq['qi'].implode())
    A = Y.filter(inz).select('qi', 'di', 'src', pl.col('pA').alias('p'))
    nz = Y.filter(~inz).join(f6acc, on=['qi', 'di'], how='semi').select('qi', 'di', 'src')
    lab = E.Vx.select('qi', 'di', 'label', 'grp')
    ref = E.evaluate_D(p2.decide_m(Y.with_columns(pl.col('pA').alias('p')), T, M))
    print(f'zone records {zq.height:,}; zone pairs {A.height:,}; non-zone F6-accepted {nz.height:,} [{time.time()-t0:.0f}s]', flush=True)
    print('f6plus-style evaluation (rule on all records): ' + ', '.join(f'{h}_{c} {ref[(h, c)]:.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India', 'mix')), flush=True)
    r0 = E.evaluate_D(run(A, nz, 0.0).join(lab, on=['qi', 'di']))
    print('test-deployable base (zone rule + F6 outside):   ' + ', '.join(f'{h}_{c} {r0[(h, c)]:.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India', 'mix')), flush=True)
    for sc in (0.25, 0.5, 0.75):
        r = E.evaluate_D(run(A, nz, sc).join(lab, on=['qi', 'di']))
        print(f'   U1 x{sc} test-deployable dF: ' + ', '.join(f'{h}_{c} {r[(h, c)] - r0[(h, c)]:+.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India', 'mix')), f'[{time.time()-t0:.0f}s]', flush=True)
else:
    newp = pl.read_parquet(sys.argv[2])
    if 'qi' not in newp.columns:   # (s1_id, cand_id, p) -> (qi, di, p)
        qmap = pl.read_parquet(f'{FW}/test_qmap.parquet').select('qi', pl.col('entity_id').alias('cand_id'))
        dmap = pl.read_parquet(f'{FW}/test_dmap.parquet').select('di', pl.col('entity_id').alias('s1_id'))
        newp = newp.join(qmap, on='cand_id').join(dmap, on='s1_id').select('qi', 'di', 'p')
    C = pl.read_parquet(f'{FW}/test_ce_all.parquet', columns=['qi', 'di', 'src', 'country', 'f6acc', 'ce2_rank', 'ce2_pnull']).filter(pl.col('country') != 'France')
    zq = pl.read_parquet(f'{FW}/test_zone_qi.parquet')
    inz = pl.col('qi').is_in(zq['qi'].implode())
    A = C.filter(inz).select('qi', 'di', 'src').join(newp.select('qi', 'di', 'p'), on=['qi', 'di'], how='left').with_columns(pl.col('p').fill_null(0.0))
    nz = C.filter(~inz & (pl.col('f6acc') == 1)).select('qi', 'di', 'src')
    print(f'test US/IN: zone pairs {A.height:,} (with combiner p {A.join(newp, on=["qi", "di"], how="semi").height:,}), non-zone F6-accepted {nz.height:,}', flush=True)
    qm = pl.read_parquet(f'{FW}/test_qmap.parquet').select('qi', pl.col('entity_id').alias('cand_id'))
    dm = pl.read_parquet(f'{FW}/test_dmap.parquet').select('di', pl.col('entity_id').alias('s1_id'))
    TAG = os.environ.get('OUT_TAG', 'usin_combiner')
    for sc, nm in ((0.0, f'{TAG}_test'), (SCALE, f'{TAG}_u1_test')):
        D = run(A, nz, sc).join(qm, on='qi').join(dm, on='di').select('s1_id', 'cand_id')
        D.write_parquet(f'{P}/sel/{nm}.parquet'); print(f'   wrote sel/{nm}.parquet: {D.height:,} US/IN pairs', flush=True)
    f6 = pl.read_parquet(f'{P}/data/f6_sel_all.parquet').join(dm.select('s1_id').join(pl.read_parquet(f'{FW}/test_dmap.parquet').select(pl.col('entity_id').alias('s1_id'), 'country'), on='s1_id'), on='s1_id').filter(pl.col('country') != 'France').select('s1_id', 'cand_id')
    k = ['s1_id', 'cand_id']
    B = pl.read_parquet(f'{P}/sel/{TAG}_test.parquet'); U = pl.read_parquet(f'{P}/sel/{TAG}_u1_test.parquet')
    for nm, D in ((f'{TAG}_test', B), (f'{TAG}_u1_test', U)):
        print(f'   {nm}: {D.height:,} pairs; vs F6 submitted US/IN ({f6.height:,}): +{D.join(f6, on=k, how="anti").height:,} / -{f6.join(D, on=k, how="anti").height:,}', flush=True)
    add = U.join(B, on=k, how='anti'); rem = B.join(U, on=k, how='anti')
    print(f'   U1 effect (u1 vs base, same p): +{add.height:,} / -{rem.height:,}', flush=True)
    # U1 changes applied on top of F6's SUBMITTED decisions (isolates U1 from any rebuild noise); one parent per vendor, caps 11 per S1
    new = pl.concat([f6.join(rem, on=k, how='anti'), add.join(f6.select('cand_id'), on='cand_id', how='anti')]).unique(maintain_order=True)
    new = new.unique('cand_id', keep='first', maintain_order=True).with_columns(pl.int_range(pl.len()).over('s1_id').alias('_r')).filter(pl.col('_r') < 11).drop('_r')
    new.write_parquet(f'{P}/sel/{TAG}_u1_on_F6sub.parquet'); add.write_parquet(f'{P}/sel/{TAG}_u1_adds.parquet'); rem.write_parquet(f'{P}/sel/{TAG}_u1_removes.parquet')
    print(f'   wrote sel/{TAG}_u1_on_F6sub.parquet: {new.height:,} US/IN pairs (F6 submitted + U1 changes), and the add/remove lists', flush=True)
print(f'done [{time.time()-t0:.0f}s]')
