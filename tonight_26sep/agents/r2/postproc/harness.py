"""Read-only evaluation harness for ensemble ideas on the India proxy (train US -> score India).

numpy/polars only (no pandas in the venv). The expected-F0.5 kernel is a verbatim copy of
src/decode.py::_expected_f05_sorted; the one-parent rule follows src/train_matcher.py::one_parent.
Macro F0.5 over ALL universe S1 of a country (incl. true pairs outside the candidates) exactly like
train_matcher.evaluate: F = 5 tp / (4k + n); n = 0 -> 1{k == 0}.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl

SCR = "/home/arush/amlc_ws/agents/ideas/ensemble_integration_scratch"
GT = "/home/arush/amlc_ws/f2/data/gt.parquet"


def _expected_f05_sorted(P: np.ndarray) -> np.ndarray:
    """Verbatim port of src/decode.py kernel. P (B, M) rows sorted decreasing -> E (B, M+1)."""
    P = np.asarray(P, dtype=np.float64)
    B, M = P.shape
    PT = np.ascontiguousarray(P.T)
    QT = 1.0 - PT
    E = np.empty((M + 1, B))
    E[0] = np.prod(QT, axis=0)
    if M == 0:
        return E.T
    pre = np.zeros((M + 1, M + 1, B))
    pre[0, 0] = 1.0
    L = 5 * M + 1
    buf = np.empty((L, B))
    for k in range(1, M + 1):
        p, q = PT[k - 1], QT[k - 1]
        prev, cur = pre[k - 1], pre[k]
        np.multiply(prev[:k + 1], q, out=cur[:k + 1])
        np.multiply(prev[:k], p, out=buf[:k])
        cur[1:k + 1] += buf[:k]
    J = np.arange(L, dtype=np.float64)
    J[0] = 1.0
    H = np.repeat((1.0 / J)[:, None], B, axis=1)
    a = np.arange(1, M + 1, dtype=np.float64)[:, None]
    for k in range(M, 0, -1):
        w = buf[:k]
        np.multiply(H[4 * k + 1:5 * k + 1], a[:k], out=w)
        w *= pre[k][1:k + 1]
        E[k] = w.sum(axis=0)
        if k > 1:
            n = 5 * (k - 1) + 1
            t = buf[:n]
            np.multiply(H[1:n + 1], PT[k - 1], out=t)
            H[:n] *= QT[k - 1]
            H[:n] += t
    E[1:] *= 5.0
    return E.T


def _chunk_task(args):
    P, = args
    perm = np.argsort(-P, axis=1, kind="stable")
    Ps = np.take_along_axis(P, perm, axis=1)
    E = _expected_f05_sorted(Ps)
    best = E.max(axis=1)
    k = np.argmax(E >= (best - 1e-12)[:, None], axis=1)
    return k.astype(np.int32), E[np.arange(len(k)), k], perm


def factorize(x):
    s = pl.Series(x)
    codes = s.cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    # re-map to 0..U-1 in order of first appearance
    uniq, first_idx, inv = np.unique(codes, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    remap = np.empty_like(order); remap[order] = np.arange(len(order))
    codes2 = remap[inv]
    uni = np.asarray(s.to_numpy())[np.sort(first_idx)]
    return codes2, uni


def decode_expected_f(codes, probs, n_ent, n_jobs=8, mem_mb=32.0):
    """Returns (selected mask, k per entity, expected F per entity)."""
    probs = np.clip(np.nan_to_num(np.asarray(probs, dtype=np.float64)), 0, 1)
    N = len(probs)
    counts = np.bincount(codes, minlength=n_ent)
    starts = np.zeros(n_ent, dtype=np.int64); np.cumsum(counts[:-1], out=starts[1:])
    grouped = np.argsort(codes, kind="stable")
    gp = probs[grouped]
    ent_by_m = np.argsort(counts, kind="stable")
    bounds = np.flatnonzero(np.diff(counts[ent_by_m])) + 1
    chunks = []
    for g in np.split(ent_by_m, bounds):
        if len(g) and counts[g[0]] > 0:
            m = int(counts[g[0]])
            bs = int(max(32, min(16384, mem_mb * 1e6 / (8.0 * ((m + 1) ** 2 + 13 * (m + 1))))))
            chunks.extend(g[i:i + bs] for i in range(0, len(g), bs))

    def block(ents):
        return starts[ents][:, None] + np.arange(int(counts[ents[0]]))[None, :]

    tasks = [(gp[block(e)],) for e in chunks]
    best_k = np.zeros(n_ent, dtype=np.int32); exp_f = np.ones(n_ent)
    order = np.empty(N, dtype=np.int64)
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(_chunk_task, tasks, chunksize=4))
    else:
        res = list(map(_chunk_task, tasks))
    for ents, (k, v, perm) in zip(chunks, res):
        best_k[ents] = k; exp_f[ents] = v
        idx = block(ents)
        order[idx] = np.take_along_axis(grouped[idx], perm, axis=1)
    pos = np.arange(N, dtype=np.int64) - np.repeat(starts, counts)
    sel_sorted = pos < np.repeat(best_k, counts)
    selected = np.zeros(N, dtype=bool)
    selected[order[sel_sorted]] = True
    return selected, best_k, exp_f


def one_parent_mask(sel, cand_codes, probs):
    idx = np.flatnonzero(sel)
    out = np.zeros(len(sel), dtype=bool)
    if len(idx) == 0:
        return out
    order = np.lexsort((-probs[idx], cand_codes[idx]))
    sidx = idx[order]
    pr = cand_codes[sidx]
    first = np.ones(len(sidx), dtype=bool)
    first[1:] = pr[1:] != pr[:-1]
    out[sidx[first]] = True
    return out


def load(country_in=True, cols=None):
    d = pl.read_parquet(os.path.join(SCR, "proxy_join.parquet"), columns=cols)
    return d.filter(pl.col("is_in") == country_in)


def n_true_for(uni):
    g = pl.read_parquet(GT).rename({"source1_entity_id": "s1_id", "matched_entity_ids": "m"})
    g = g.join(pl.DataFrame({"s1_id": list(uni)}), on="s1_id", how="semi")
    g = g.with_columns(pl.col("m").fill_null("").str.split(",").list.eval(
        pl.element().filter(pl.element() != "")).list.len().alias("n_true"))
    m = dict(zip(g["s1_id"].to_list(), g["n_true"].to_list()))
    return np.array([m[s] for s in uni], dtype=np.int64)


class Evaluator:
    def __init__(self, d: pl.DataFrame, n_jobs=8):
        self.d = d
        self.s1_codes, self.s1_uni = factorize(d["s1_id"].to_numpy())
        self.cand_codes, _ = factorize(d["cand_id"].to_numpy())
        self.y = d["label"].to_numpy().astype(np.int8)
        self.n_true = n_true_for(self.s1_uni)
        self.E = len(self.s1_uni)
        self.n_jobs = n_jobs

    def decode(self, p, one_parent=True):
        p = np.clip(np.nan_to_num(np.asarray(p, dtype=np.float64)), 0, 1)
        sel, k, ef = decode_expected_f(self.s1_codes, p, self.E, n_jobs=self.n_jobs)
        if one_parent:
            sel = one_parent_mask(sel, self.cand_codes, p)
        return sel, ef

    def score_mask(self, sel):
        k = np.bincount(self.s1_codes, weights=sel.astype(np.float64), minlength=self.E)
        tp = np.bincount(self.s1_codes, weights=(sel & (self.y == 1)).astype(np.float64), minlength=self.E)
        n = self.n_true.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(n == 0, (k == 0).astype(float), np.where(k == 0, 0.0, 5 * tp / (4 * k + n)))
        return f

    def f05(self, p, **kw):
        sel, ef = self.decode(p, **kw)
        f = self.score_mask(sel)
        return float(f.mean()), sel, f, ef

    def stats(self, sel):
        tp = int((sel & (self.y == 1)).sum()); k = int(sel.sum())
        return dict(pred=k, tp=tp, fp=k - tp, prec=round(tp / max(k, 1), 5),
                    pair_rec=round(tp / self.n_true.sum(), 5), per_s1=round(k / self.E, 4))
