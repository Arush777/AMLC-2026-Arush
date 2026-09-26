"""U1 set-context prior (generator (S2, S3) split of an S1's true matches), label-free. H from train gt (data/H_s2s3.npy).
u1(df, pcol, scale, c0): logit p' = logit p + scale * (log H(n2o+d2, n3o+d3) / H(n2o, n3o) - c0) on uncertain rows
(0.03 <= p <= 0.97), n2o/n3o = the S1's OTHER confident (p >= 0.5) matches by source (capped at 4).
c0 = centring constant = p-weighted mean offset over uncertain rows of the recipe's US OOF (India rehearsal: -0.2191)."""
import numpy as np, polars as pl
Hh = np.load('/home/arush/amlc_ws/agents/r2/postproc/data/H_s2s3.npy')
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
sg = lambda z: 1 / (1 + np.exp(-z))
C0_INDIA_REHEARSAL = -0.2191


def cells(df, pcol, conf_t=0.5):
    if 'is2' not in df.columns:
        df = df.with_columns(pl.col('cand_id').str.starts_with('S2').alias('is2'))
    df = df.with_columns(conf=pl.col(pcol) >= conf_t)
    tot = df.group_by('s1_id').agg(c2=(pl.col('conf') & pl.col('is2')).sum(), c3=(pl.col('conf') & ~pl.col('is2')).sum())
    df = df.join(tot, on='s1_id', how='left', maintain_order='left').with_columns(
        n2o=(pl.col('c2') - (pl.col('conf') & pl.col('is2')).cast(pl.UInt32)).clip(0, 4),
        n3o=(pl.col('c3') - (pl.col('conf') & ~pl.col('is2')).cast(pl.UInt32)).clip(0, 4))
    return df


def offsets(df):
    n2 = df['n2o'].to_numpy().astype(int); n3 = df['n3o'].to_numpy().astype(int); s2 = df['is2'].to_numpy().astype(int)
    return np.log(Hh[n2 + s2, n3 + (1 - s2)] / Hh[n2, n3])


def centring(df_src, pcol):
    x = cells(df_src, pcol); p = x[pcol].to_numpy().astype(np.float64)
    unc = (p >= 0.03) & (p <= 0.97); g = offsets(x); w = p * unc
    return float((g * w).sum() / w.sum())


def u1(df, pcol, scale=0.5, c0=C0_INDIA_REHEARSAL):
    x = cells(df, pcol); p = x[pcol].to_numpy().astype(np.float64)
    unc = (p >= 0.03) & (p <= 0.97)
    return np.where(unc, sg(lg(p) + scale * (offsets(x) - c0)), p)
