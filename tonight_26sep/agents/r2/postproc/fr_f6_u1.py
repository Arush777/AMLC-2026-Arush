"""U1 x0.5 on F6's France probabilities (rebuilt by f6plus), decided with F6's France rule (t 0.6, m 0; caps 5 S2 / 6 S3).
Input: parquet with (s1_id, cand_id, p) or (qi, di, p) for F6's France candidate pairs.
Output: the U1 changes (adds / removes, computed on the same p) applied ON TOP OF a France base selection (default F6's submitted
France pairs), one parent per vendor (existing first), cap 11 per S1.  python fr_f6_u1.py <p.parquet> [base_sel.parquet] [T M]"""
import sys, os
import numpy as np, polars as pl
Hh = np.load('/home/arush/amlc_ws/agents/r2/postproc/data/H_s2s3.npy')
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))); sg = lambda z: 1 / (1 + np.exp(-z))
W = '/home/arush/amlc_ws'; P = f'{W}/agents/r2/postproc'; FW = f'{W}/agents/r2/f6plus/work'; k = ['s1_id', 'cand_id']
pp = pl.read_parquet(sys.argv[1])
base_path = sys.argv[2] if len(sys.argv) > 2 else f'{W}/heur/sel_F6.parquet'
T, M = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.6, 0.0)
SC = float(os.environ.get('U1_SCALE', 0.5)); TAG = os.environ.get('OUT_TAG', 'fr_f6')
if 'qi' in pp.columns and 's1_id' not in pp.columns:
    pp = pp.join(pl.read_parquet(f'{FW}/test_qmap.parquet').select('qi', pl.col('entity_id').alias('cand_id')), on='qi').join(
        pl.read_parquet(f'{FW}/test_dmap.parquet').select('di', pl.col('entity_id').alias('s1_id')), on='di')
pp = pp.select('s1_id', 'cand_id', 'p').with_columns(pl.col('cand_id').str.starts_with('S2').alias('is2'))


def decide(X, t, m):
    srt = X.sort(['cand_id', 'p'], descending=[False, True]).with_columns(pl.col('p').cum_count().over('cand_id').alias('_k'))
    best = srt.filter(pl.col('_k') == 1).join(srt.filter(pl.col('_k') == 2).select('cand_id', pl.col('p').alias('_p2')), on='cand_id', how='left')
    best = best.with_columns(pl.col('_p2').fill_null(0.0)).filter((pl.col('p') >= t) & (pl.col('p') - pl.col('_p2') >= m))
    best = best.with_columns(pl.col('p').rank('ordinal', descending=True).over(['s1_id', 'is2']).alias('_r'))
    return best.filter((pl.col('is2') & (pl.col('_r') <= 5)) | (~pl.col('is2') & (pl.col('_r') <= 6))).select(k)


def u1(X, sc):
    X = X.with_columns((pl.col('p') >= 0.5).alias('conf'))
    tot = X.group_by('s1_id').agg(c2=(pl.col('conf') & pl.col('is2')).sum(), c3=(pl.col('conf') & ~pl.col('is2')).sum())
    X = X.join(tot, on='s1_id', how='left', maintain_order='left').with_columns(
        n2o=(pl.col('c2') - (pl.col('conf') & pl.col('is2')).cast(pl.UInt32)).clip(0, 4), n3o=(pl.col('c3') - (pl.col('conf') & ~pl.col('is2')).cast(pl.UInt32)).clip(0, 4))
    n2 = X['n2o'].to_numpy().astype(int); n3 = X['n3o'].to_numpy().astype(int); s2 = X['is2'].to_numpy().astype(int)
    g = np.log(Hh[n2 + s2, n3 + (1 - s2)] / Hh[n2, n3]); p = X['p'].to_numpy().astype(np.float64)
    unc = (p >= 0.03) & (p <= 0.97); w = p * unc; c0 = float((g * w).sum() / w.sum())
    print(f'U1 x{sc}: c0 {c0:.4f}, rows moved {int(unc.sum()):,}', flush=True)
    return X.select('s1_id', 'cand_id', 'is2').with_columns(pl.Series('p', np.where(unc, sg(lg(p) + sc * (g - c0)), p)))


B = decide(pp, T, M); U = decide(u1(pp, SC), T, M)
f6 = pl.read_parquet(f'{W}/heur/sel_F6.parquet').select(k)
print(f'rule ({T},{M}) on the given p: {B.height:,} France pairs; vs F6 submitted {f6.height:,}: only rebuilt {B.join(f6, on=k, how="anti").height:,}, only F6 {f6.join(B, on=k, how="anti").height:,}')
add = U.join(B, on=k, how='anti'); rem = B.join(U, on=k, how='anti')
print(f'U1 effect: +{add.height:,} / -{rem.height:,}')
base = pl.read_parquet(base_path).select(k)
new = pl.concat([base.join(rem, on=k, how='anti'), add.join(base.select('cand_id'), on='cand_id', how='anti')]).unique(maintain_order=True)
new = new.unique('cand_id', keep='first', maintain_order=True).with_columns(pl.int_range(pl.len()).over('s1_id').alias('_r')).filter(pl.col('_r') < 11).drop('_r')
N = 259452
print(f'base {os.path.basename(base_path)} {base.height:,} ({base.height / N:.4f}/S1, empty {(N - base["s1_id"].n_unique()) / N:.4f}) -> '
      f'{new.height:,} ({new.height / N:.4f}/S1, empty {(N - new["s1_id"].n_unique()) / N:.4f})')
new.write_parquet(f'{P}/sel/{TAG}_u1.parquet'); add.write_parquet(f'{P}/sel/{TAG}_u1_adds.parquet'); rem.write_parquet(f'{P}/sel/{TAG}_u1_removes.parquet')
print(f'wrote sel/{TAG}_u1.parquet (+ _adds/_removes)')
