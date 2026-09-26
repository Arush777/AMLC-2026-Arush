"""India rehearsal toolkit (train US only -> score India with real labels). Postproc agent, round 2.
Members (India rows = fold < 0):  q35 = Q_India (Qwen3.5 fusion, 0.96755), strip = noise-strip gate out_A (0.97117),
nollm = no-LLM fusion (0.9119); blend = logit 0.8*strip + 0.2*nollm (0.97210 per the R2 briefing).
Evaluation = harness.Evaluator: macro F0.5 over all universe S1 (true pairs outside candidates count as misses)."""
import os, sys
import numpy as np, polars as pl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H

W = '/home/arush/amlc_ws'
P = f'{W}/agents/r2/postproc'
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
sg = lambda z: 1 / (1 + np.exp(-z))


def load(country='india', cache=True):
    f = f'{P}/data/{country}_members.parquet'
    if cache and os.path.exists(f):
        return pl.read_parquet(f)
    flt = (pl.col('fold') < 0) if country == 'india' else (pl.col('fold') >= 0)
    Q = pl.read_parquet(f'{W}/box/exp26/q35/Q_India/oof.parquet').filter(flt).select('s1_id', 'cand_id', 'label', 'fold', pl.col('cal').alias('p_q35'))
    A = pl.read_parquet(f'{W}/gates/noise/R/exp26/noise/out_A/oof.parquet').filter(flt).select('s1_id', 'cand_id', pl.col('cal').alias('p_strip'))
    N = pl.read_parquet(f'{W}/box/exp26/q35/loco_dense_India_oof.parquet').filter(flt).select('s1_id', 'cand_id', pl.col('cal').alias('p_nollm'))
    d = Q.join(A, on=['s1_id', 'cand_id'], how='inner').join(N, on=['s1_id', 'cand_id'], how='inner')
    assert d.height == Q.height == A.height == N.height, (d.height, Q.height, A.height, N.height)
    pb = sg(0.8 * lg(d['p_strip'].to_numpy().astype(np.float64)) + 0.2 * lg(d['p_nollm'].to_numpy().astype(np.float64)))
    d = d.with_columns(pl.Series('p_blend', pb), pl.col('cand_id').str.starts_with('S2').alias('is2'))
    d.write_parquet(f)
    return d


def orphan_sim(d, rate=0.89, seed=0):
    """test-like decoy density: every orphan vendor (no true parent in train gt) is duplicated w.p. `rate` (same scores)."""
    pairs = pl.read_parquet(f'{W}/f2/data/pairs.parquet').select(pl.col('b').alias('cand_id'))
    orph = d.select('cand_id').unique().join(pairs, on='cand_id', how='anti').sort('cand_id')
    rng = np.random.default_rng(seed)
    dv = orph.filter(pl.Series(rng.random(orph.height) < rate))
    dup = d.join(dv, on='cand_id', how='semi').with_columns(pl.col('cand_id') + '#dup')
    return pl.concat([d, dup])


def vendor_rule(ev, p, t=0.5, m=0.3, cap2=5, cap3=6, is2=None):
    """F6's decision rule on any pair table: each vendor -> its best S1 if p >= t and p - p2 >= m; caps per S1 per source."""
    p = np.asarray(p, dtype=np.float64)
    v = ev.cand_codes; s = ev.s1_codes
    order = np.lexsort((-p, v))
    vs = v[order]
    first = np.ones(len(vs), bool); first[1:] = vs[1:] != vs[:-1]
    second = np.zeros(len(vs), bool); second[1:] = first[:-1] & ~first[1:]
    p2 = np.zeros(int(v.max()) + 1); p2[vs[second]] = p[order][second]
    best = order[first]
    ok = (p[best] >= t) & (p[best] - p2[v[best]] >= m)
    cand = best[ok]
    sel = np.zeros(len(p), bool)
    if is2 is None:
        sel[cand] = True
        return sel
    # caps: rank by p within (S1, source)
    src = is2[cand].astype(np.int64)
    o2 = np.lexsort((-p[cand], src, s[cand]))
    cs = cand[o2]; key = s[cs] * 2 + is2[cs].astype(np.int64)
    st = np.ones(len(cs), bool); st[1:] = key[1:] != key[:-1]
    grp_start = np.maximum.accumulate(np.where(st, np.arange(len(cs)), 0))
    rank = np.arange(len(cs)) - grp_start
    capv = np.where(is2[cs], cap2, cap3)
    sel[cs[rank < capv]] = True
    return sel


def evaluator(d, n_jobs=12):
    return H.Evaluator(d, n_jobs=n_jobs)


def report(ev, sel, tag, base=None):
    f = float(ev.score_mask(sel).mean()); st = ev.stats(sel)
    dl = '' if base is None else f'  d {f - base:+.5f}'
    print(f'{tag:70s} F0.5 {f:.5f}{dl}  pred {st["pred"]:,} TP {st["tp"]:,} FP {st["fp"]:,} prec {st["prec"]:.4f} /S1 {st["per_s1"]:.4f}', flush=True)
    return f
