"""Append embedding-cosine and BM25 similarity columns to a candidate-pairs parquet.

    python -m src.add_pair_scores --cands IN.parquet --out OUT.parquet --norm-dir DIR --split train|test \
        [--emb-dir EMB] [--bm25] [--workers 16]

Input: the blocking output (src/blocking.py): s1_id, cand_id, country (lowercase), src, ... . Every
input column and the row order are preserved; new float32 columns are appended (or replaced in
place when the input already has them):

  sim_e5_full, sim_e5_name   (--emb-dir) dot product of the L2-normalised e5 vectors of the S1
                             record and the candidate, EMB/e5_{variant}/{table}.npy (float16,
                             n_rows x dim) + EMB/e5_{variant}/{table}_ids.parquet (entity_id in
                             row order). NaN when either id is missing from the embeddings.
  sim_bm25_word              (--bm25) Okapi BM25 (k1=1.5, b=0.75) of the candidate as document
                             against the S1 record as query (binary query term weights), word
                             unigrams (CountVectorizer, token_pattern (?u)\\b\\w+\\b) of
                             name_translit + ' ' + ' '.join(addr_tokens_translit) (name_core
                             when name_translit is blank, as in src/blocking.py). IDF and avgdl
                             come from ALL S2+S3 records of the pair's country.
  sim_bm25_word_norm         sim_bm25_word / the query's self-score (the BM25 score of the S1
                             text as a document of the same collection; query terms absent from
                             the pool count with df=0), about [0, 1]; NaN for an empty query.

Execution: ids are mapped to rows once through dictionary-encoded key columns (pyarrow hash
lookups on the unique ids only). Embeddings: one variant at a time; the arrays are read fully
into RAM with parallel reads (--in-memory, default) or used through np.load(mmap_mode='r');
pairs are processed in chunks of --chunk-pairs, each chunk sorted by row index for locality
(S1 row in memory, pool row with mmap) and cut into blocks that a thread pool turns into float32
row-wise dot products (numpy releases the GIL in gather / cast / einsum). BM25: one country at a
time (only that country's pool matrix is alive); the pool and query texts are tokenised by forked
CountVectorizer workers, then W[cand_rows].multiply(Qb[s1_rows]).sum(axis=1) over pair chunks
in a thread pool (scipy's sparsetools release the GIL). The output is streamed batch by batch
from the input file (zstd), via a temporary file renamed at the end.
"""
from __future__ import annotations

import argparse
import gc
import multiprocessing as mp
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

warnings.filterwarnings("ignore", message=r".*fork.*")

TABLES = {"train": ("s1", "s2", "s3"), "test": ("t1", "t2", "t3")}
TOKEN_PATTERN = r"(?u)\b\w+\b"
EMB_COLS = {"full": "sim_e5_full", "name": "sim_e5_name"}
BM25_COLS = ("sim_bm25_word", "sim_bm25_word_norm")

_T0 = time.time()


# ----------------------------------------------------------------------------------------------
# logging
# ----------------------------------------------------------------------------------------------
def _rss_gb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1e9
    except Exception:  # noqa: BLE001
        try:
            with open("/proc/self/statm") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
        except Exception:  # noqa: BLE001
            return None


def _peak_gb() -> float:
    import resource

    scale = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e9


def log(msg: str) -> None:
    rss = _rss_gb()
    r = f" rss={rss:.2f}GB" if rss is not None else ""
    print(f"[{time.time() - _T0:8.1f}s{r}] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"WARNING: {msg}", file=sys.stderr, flush=True)
    log(f"WARNING: {msg}")


def _rate(n: int, dt: float) -> str:
    return f"{n:,} pairs in {dt:.1f}s = {n / max(dt, 1e-9):,.0f} pairs/s"


# ----------------------------------------------------------------------------------------------
# id handling
# ----------------------------------------------------------------------------------------------
def _clean_ids(a) -> pa.Array:
    """ids as a stripped large_string Array (nulls -> '')."""
    if isinstance(a, pa.ChunkedArray):
        a = a.combine_chunks() if a.num_chunks != 1 else a.chunk(0)
    a = pc.cast(a, pa.large_string())
    return pc.utf8_trim_whitespace(pc.fill_null(a, ""))


def _dict_codes(col: pa.ChunkedArray) -> tuple[pa.Array, np.ndarray]:
    """(unique values as large_string, int32 code per row; -1 for null)."""
    if not pa.types.is_dictionary(col.type):
        col = pc.dictionary_encode(col)
    if isinstance(col, pa.Array):
        col = pa.chunked_array([col])
    if col.num_chunks == 0:
        return pa.array([], pa.large_string()), np.zeros(0, np.int32)
    col = pa.table({"x": col}).unify_dictionaries().column("x")
    values = _clean_ids(col.chunk(0).dictionary)
    codes = np.concatenate([np.asarray(pc.fill_null(ch.indices, -1).to_numpy(zero_copy_only=False))
                            for ch in col.chunks]).astype(np.int32, copy=False)
    return values, codes


def _lookup(values: pa.Array, ids: pa.Array) -> np.ndarray:
    """Row of each value in ``ids`` (first occurrence), -1 when absent. int32."""
    if len(values) == 0:
        return np.zeros(0, np.int32)
    r = pc.index_in(values, value_set=ids)
    return np.asarray(pc.fill_null(r, -1).to_numpy(zero_copy_only=False)).astype(np.int32, copy=False)


def _per_pair(dict_map: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """dict-level map -> pair-level (codes -1 -> -1)."""
    if len(dict_map) == 0:
        return np.full(len(codes), -1, np.int32)
    out = dict_map[np.maximum(codes, 0)]
    out[codes < 0] = -1
    return out


class Keys:
    """Candidate keys as dictionary codes: s1 / cand / country."""

    def __init__(self, path: str, need_country: bool):
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        missing = [c for c in ("s1_id", "cand_id") + (("country",) if need_country else ()) if c not in names]
        if missing:
            raise SystemExit(f"{path}: candidate parquet lacks {missing}; has {names}")
        cols = ["s1_id", "cand_id"] + (["country"] if "country" in names else [])
        t = pq.read_table(path, columns=cols, read_dictionary=cols)
        self.n = t.num_rows
        self.s1_vals, self.s1_codes = _dict_codes(t.column("s1_id"))
        self.cand_vals, self.cand_codes = _dict_codes(t.column("cand_id"))
        if "country" in cols:
            self.ctry_vals, self.ctry_codes = _dict_codes(t.column("country"))
        else:
            self.ctry_vals, self.ctry_codes = pa.array([], pa.large_string()), np.full(self.n, -1, np.int32)
        del t


# ----------------------------------------------------------------------------------------------
# embeddings
# ----------------------------------------------------------------------------------------------
def _read_into(path: str, offset: int, buf: memoryview) -> None:
    with open(path, "rb", buffering=0) as f:
        f.seek(offset)
        while len(buf):
            k = f.readinto(buf)
            if not k:
                raise OSError(f"{path}: short read at offset {offset}")
            buf = buf[k:]
            offset += k


def load_npy(path: str, in_memory: bool, threads: int) -> np.ndarray:
    """(n, dim) array: fully read into RAM with parallel reads, or a read-only memory map."""
    mm = np.load(path, mmap_mode="r")
    if mm.ndim != 2:
        raise SystemExit(f"{path}: expected a 2-D array, got shape {mm.shape}")
    if not in_memory:
        return np.asarray(mm)
    if not mm.flags.c_contiguous:
        return np.ascontiguousarray(mm)
    arr = np.empty(mm.shape, dtype=mm.dtype)
    buf = memoryview(arr.reshape(-1).view(np.uint8))
    nbytes, off0 = arr.nbytes, int(mm.offset)
    del mm
    step = max(64 << 20, -(-nbytes // max(threads, 1)))
    with ThreadPoolExecutor(max(threads, 1)) as ex:
        futs = [ex.submit(_read_into, path, off0 + lo, buf[lo:min(lo + step, nbytes)]) for lo in range(0, nbytes, step)]
        for f in futs:
            f.result()
    return arr


def _emb_ids(emb_dir: str, variant: str, table: str, norm_ids: pa.Array | None, n_rows: int) -> pa.Array:
    """entity_id per embedding row: from {table}_ids.parquet (checked against the norm parquet
    order, which it normally equals), else the norm order when the row counts agree."""
    p = os.path.join(emb_dir, f"e5_{variant}", f"{table}_ids.parquet")
    if os.path.exists(p):
        pf = pq.ParquetFile(p)
        col = "entity_id" if "entity_id" in pf.schema_arrow.names else pf.schema_arrow.names[0]
        ids = _clean_ids(pq.read_table(p, columns=[col]).column(col))
        if len(ids) != n_rows:
            raise SystemExit(f"{p}: {len(ids):,} ids but the .npy has {n_rows:,} rows")
        if norm_ids is not None:
            same = len(norm_ids) == len(ids) and bool(pc.all(pc.equal(norm_ids, ids)).as_py() if len(ids) else True)
            if not same:
                absent = int(pc.sum(pc.invert(pc.is_in(norm_ids, value_set=ids))).as_py() or 0)
                warn(f"e5_{variant}/{table}: ids parquet does not match the norm parquet order ({len(ids):,} ids vs "
                     f"{len(norm_ids):,} norm rows, {absent:,} norm ids absent); using the ids parquet order")
        return ids
    if norm_ids is not None and len(norm_ids) == n_rows:
        warn(f"{p} missing; assuming the norm parquet row order for e5_{variant}/{table}")
        return norm_ids
    raise SystemExit(f"{p} missing and the norm parquet row count does not match the .npy ({n_rows:,} rows)")


def _dot_block(E1: np.ndarray, P: np.ndarray, r1: np.ndarray, r2: np.ndarray, idx: np.ndarray,
               out: np.ndarray) -> None:
    u, inv = np.unique(r1[idx], return_inverse=True)
    A = E1[u].astype(np.float32)                      # few unique S1 rows per block
    B = P[r2[idx]].astype(np.float32)
    out[idx] = np.einsum("ij,ij->i", A[inv.reshape(-1)], B)


def emb_sims(E1: np.ndarray, pools: list, s1e: np.ndarray, ptab: np.ndarray, pe: np.ndarray, *,
             chunk: int, block: int, threads: int, sort_by: str) -> np.ndarray:
    """Row-wise cosine between E1[s1e] and pools[ptab][pe]; NaN where s1e/ptab is -1."""
    n = len(s1e)
    out = np.full(n, np.nan, dtype=np.float32)
    with ThreadPoolExecutor(max(threads, 1)) as ex:
        for lo in range(0, n, chunk):
            hi = min(lo + chunk, n)
            a, t, b, o = s1e[lo:hi], ptab[lo:hi], pe[lo:hi], out[lo:hi]
            ok = a >= 0
            futs = []
            for k, P in enumerate(pools):
                sel = np.flatnonzero(ok & (t == k))
                if not len(sel):
                    continue
                key = b[sel] if sort_by == "pool" else a[sel]
                sel = sel[np.argsort(key, kind="stable")]
                futs += [ex.submit(_dot_block, E1, P, a, b, sel[i:i + block], o) for i in range(0, len(sel), block)]
            for f in futs:
                f.result()
    return out


def run_embeddings(keys: Keys, args) -> dict:
    t1, t2, t3 = TABLES[args.split]
    norm_ids = {}
    for tb in (t1, t2, t3):
        p = os.path.join(args.norm_dir, f"{tb}.parquet")
        norm_ids[tb] = _clean_ids(pq.read_table(p, columns=["entity_id"]).column("entity_id")) if os.path.exists(p) else None
    res = {}
    for variant in args.emb_variants:
        col = EMB_COLS.get(variant, f"sim_e5_{variant}")
        ts = time.time()
        log(f">> {col}: e5_{variant} ({'in-memory' if args.in_memory else 'mmap'})")
        arrs, ids = {}, {}
        for tb in (t1, t2, t3):
            p = os.path.join(args.emb_dir, f"e5_{variant}", f"{tb}.npy")
            if not os.path.exists(p):
                raise SystemExit(f"missing embedding file {p}")
            t = time.time()
            arrs[tb] = load_npy(p, args.in_memory, args.workers)
            dt = time.time() - t
            ids[tb] = _emb_ids(args.emb_dir, variant, tb, norm_ids[tb], arrs[tb].shape[0])
            log(f"   {tb}: {arrs[tb].shape} {arrs[tb].dtype} {arrs[tb].nbytes / 1e9:.2f} GB "
                f"{'read' if args.in_memory else 'mapped'} in {dt:.1f}s"
                + (f" ({arrs[tb].nbytes / 1e9 / max(dt, 1e-9):.2f} GB/s)" if args.in_memory else ""))
        dims = {arrs[tb].shape[1] for tb in arrs}
        if len(dims) != 1:
            raise SystemExit(f"e5_{variant}: inconsistent dims {dims}")
        t = time.time()
        s1e = _per_pair(_lookup(keys.s1_vals, ids[t1]), keys.s1_codes)
        m2, m3 = _lookup(keys.cand_vals, ids[t2]), _lookup(keys.cand_vals, ids[t3])
        tab_d = np.where(m2 >= 0, 0, np.where(m3 >= 0, 1, -1)).astype(np.int8)
        row_d = np.where(m2 >= 0, m2, m3).astype(np.int32)
        ptab = _per_pair(tab_d, keys.cand_codes).astype(np.int8)
        pe = _per_pair(row_d, keys.cand_codes)
        del m2, m3, tab_d, row_d
        n_s1_miss, n_c_miss = int((s1e < 0).sum()), int((ptab < 0).sum())
        n_miss = int(((s1e < 0) | (ptab < 0)).sum())
        if n_miss:
            warn(f"{col}: {n_miss:,} of {keys.n:,} pairs have an id missing from the e5_{variant} embeddings "
                 f"(s1 side {n_s1_miss:,}, candidate side {n_c_miss:,}) -> NaN")
        log(f"   id -> row maps in {time.time() - t:.1f}s")
        t = time.time()
        res[col] = emb_sims(arrs[t1], [arrs[t2], arrs[t3]], s1e, ptab, pe, chunk=args.chunk_pairs,
                            block=args.block_rows, threads=args.workers,
                            sort_by="s1" if args.in_memory else "pool")
        dt = time.time() - t
        v = res[col][np.isfinite(res[col])]
        log(f"   {col}: dot products {_rate(keys.n, dt)}"
            + (f"; mean {v.mean():.4f} min {v.min():.4f} max {v.max():.4f}" if len(v) else ""))
        del arrs, ids, s1e, ptab, pe
        gc.collect()
        log(f"<< {col}: {_rate(keys.n, time.time() - ts)} (stage total incl. loading)")
    return res


# ----------------------------------------------------------------------------------------------
# BM25
# ----------------------------------------------------------------------------------------------
def record_text(t: pa.Table) -> pa.Array:
    """name_translit (name_core when blank) + ' ' + ' '.join(addr_tokens_translit)."""
    n = t.num_rows
    names = t.column_names
    empty = pa.array([""] * n, pa.large_string())
    core = pc.fill_null(pc.cast(t.column("name_core"), pa.large_string()), "") if "name_core" in names else empty
    if "name_translit" in names:
        name = pc.fill_null(pc.cast(t.column("name_translit"), pa.large_string()), "")
        name = pc.if_else(pc.equal(pc.utf8_trim_whitespace(name), ""), core, name)
    else:
        name = core
    if "addr_tokens_translit" in names:
        a = pc.cast(t.column("addr_tokens_translit"), pa.list_(pa.large_string()))
        addr = pc.fill_null(pc.binary_join(a, pa.scalar(" ", pa.large_string())), "")
    else:
        addr = empty
    txt = pc.binary_join_element_wise(name, addr, pa.scalar(" ", pa.large_string()))
    return txt.combine_chunks() if isinstance(txt, pa.ChunkedArray) else txt


def _read_norm(path: str) -> pa.Table:
    have = set(pq.ParquetFile(path).schema_arrow.names)
    if "entity_id" not in have:
        raise SystemExit(f"{path}: no entity_id column")
    cols = [c for c in ("entity_id", "country", "name_translit", "name_core", "addr_tokens_translit") if c in have]
    return pq.read_table(path, columns=cols)


_CV_TEXTS = None  # pa.Array or list of str; set in the parent before forking, read-only in the workers


def _cv_part(bounds):
    lo, hi = bounds
    texts = _CV_TEXTS[lo:hi]
    if isinstance(texts, pa.Array):
        texts = texts.to_pylist()  # each worker converts only its own slice
    cv = CountVectorizer(token_pattern=TOKEN_PATTERN, dtype=np.float32)
    try:
        X = cv.fit_transform(texts).tocsr()
    except ValueError:  # empty vocabulary: no tokens in this slice
        return lo, sp.csr_matrix((hi - lo, 0), dtype=np.float32), []
    return lo, X, cv.get_feature_names_out().tolist()


def count_matrix(texts, workers: int, min_part: int = 100_000) -> tuple[sp.csr_matrix, dict]:
    """Term-count CSR (float32, sorted indices) + {term: column} for a pa.Array / list of texts;
    CountVectorizer over contiguous parts in forked workers, vocabularies merged afterwards."""
    global _CV_TEXTS
    n = len(texts)
    nparts = max(1, min(workers, n // min_part))
    bounds = [(n * i // nparts, n * (i + 1) // nparts) for i in range(nparts)]
    _CV_TEXTS = texts
    try:
        if nparts == 1:
            parts = [_cv_part(bounds[0])]
        else:
            with mp.get_context("fork").Pool(nparts) as pool:
                parts = pool.map(_cv_part, bounds, chunksize=1)
    finally:
        _CV_TEXTS = None
    vocab: dict = {}
    mats = []
    for lo, X, terms in sorted(parts, key=lambda r: r[0]):
        colmap = np.fromiter((vocab.setdefault(w, len(vocab)) for w in terms), dtype=np.int32, count=len(terms))
        mats.append((X.data, colmap[X.indices] if len(terms) else X.indices.astype(np.int32), X.indptr, X.shape[0]))
    V = len(vocab)
    blocks = [sp.csr_matrix((d, i, p), shape=(r, V)) for d, i, p, r in mats]
    M = sp.vstack(blocks, format="csr") if len(blocks) > 1 else blocks[0]
    M = sp.csr_matrix(M, dtype=np.float32)
    M.has_sorted_indices = False
    M.sort_indices()
    return M, vocab


def bm25_weights(X: sp.csr_matrix, k1: float, b: float):
    """W[d, t] = idf_t * tf (k1 + 1) / (tf + k1 (1 - b + b dl_d / avgdl)), idf_t = ln((N - df + .5)/(df + .5) + 1).
    Returns (W float32 CSR, df, N, avgdl)."""
    N = X.shape[0]
    df = np.bincount(X.indices, minlength=X.shape[1]).astype(np.float64)
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0)
    dl = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
    avgdl = float(dl.mean()) if N and dl.mean() > 0 else 1.0
    kd = k1 * (1.0 - b + b * dl / avgdl)
    tf = X.data.astype(np.float64)
    w = idf[X.indices] * tf * (k1 + 1.0) / (tf + np.repeat(kd, np.diff(X.indptr)))
    W = sp.csr_matrix((w.astype(np.float32), X.indices, X.indptr), shape=X.shape)
    W.has_sorted_indices = X.has_sorted_indices
    return W, df, N, avgdl


def query_side(XQ: sp.csr_matrix, qvocab: dict, vocab: dict, df: np.ndarray, N: int, avgdl: float,
               k1: float, b: float):
    """Binary query matrix in the pool's columns + per-query self-score (the query text scored as a
    document of the pool collection; terms absent from the pool have df = 0)."""
    nq = XQ.shape[0]
    qterms = [None] * len(qvocab)
    for w, j in qvocab.items():
        qterms[j] = w
    colmap = np.fromiter((vocab.get(w, -1) for w in qterms), dtype=np.int64, count=len(qterms))
    rows = np.repeat(np.arange(nq), np.diff(XQ.indptr))
    pcol = colmap[XQ.indices] if len(colmap) else np.zeros(0, np.int64)
    dfq = np.where(pcol >= 0, df[np.maximum(pcol, 0)], 0.0) if len(df) else np.zeros(len(pcol))
    idfq = np.log((N - dfq + 0.5) / (dfq + 0.5) + 1.0)
    dlq = np.asarray(XQ.sum(axis=1), dtype=np.float64).ravel()
    tf = XQ.data.astype(np.float64)
    wq = (idfq * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dlq[rows] / avgdl))).astype(np.float32)
    self_score = np.bincount(rows, weights=wq.astype(np.float64), minlength=nq)
    keep = pcol >= 0
    Qb = sp.csr_matrix((np.ones(int(keep.sum()), np.float32), (rows[keep], pcol[keep])), shape=(nq, len(vocab)))
    Qb.sort_indices()
    return Qb, self_score


def _bm25_block(W, Qb, d, q, lo, hi, out):
    s = W[d[lo:hi]].multiply(Qb[q[lo:hi]]).sum(axis=1)
    out[lo:hi] = np.asarray(s, dtype=np.float64).ravel()


def run_bm25(keys: Keys, args) -> dict:
    ts = time.time()
    log(">> sim_bm25_word: loading normalised tables")
    t1, t2, t3 = TABLES[args.split]
    s1t = _read_norm(os.path.join(args.norm_dir, f"{t1}.parquet"))
    p2 = _read_norm(os.path.join(args.norm_dir, f"{t2}.parquet"))
    p3 = _read_norm(os.path.join(args.norm_dir, f"{t3}.parquet"))
    n2 = p2.num_rows
    s1_ids = _clean_ids(s1t.column("entity_id"))
    pool_ids = _clean_ids(pa.chunked_array([_clean_ids(p2.column("entity_id")), _clean_ids(p3.column("entity_id"))]))
    s1_text = record_text(s1t)
    pool_text = pa.concat_arrays([record_text(p2), record_text(p3)])
    pool_ctry = pa.concat_arrays([_clean_ids(p.column("country")) if "country" in p.column_names
                                  else pa.array([""] * p.num_rows, pa.large_string()) for p in (p2, p3)])
    del s1t, p2, p3
    s1r = _per_pair(_lookup(keys.s1_vals, s1_ids), keys.s1_codes)       # S1 norm row per pair
    pr = _per_pair(_lookup(keys.cand_vals, pool_ids), keys.cand_codes)   # pool norm row per pair (s2 then s3)
    n_miss = int(((s1r < 0) | (pr < 0)).sum())
    if n_miss:
        warn(f"sim_bm25_word: {n_miss:,} pairs reference ids missing from the normalised tables -> NaN")
    log(f"   S1 {len(s1_ids):,} rows, pool {len(pool_ids):,} rows ({n2:,} {t2} + {len(pool_ids) - n2:,} {t3}); "
        f"id maps done ({time.time() - ts:.1f}s)")
    score = np.full(keys.n, np.nan, dtype=np.float32)
    norm = np.full(keys.n, np.nan, dtype=np.float32)
    countries = keys.ctry_vals.to_pylist()
    cc = keys.ctry_codes.astype(np.int16) if len(countries) < 32000 else keys.ctry_codes  # int16: radix sort
    order = np.argsort(cc, kind="stable")
    bounds = np.searchsorted(cc[order], np.arange(-1, len(countries) + 1))
    del cc
    n_null_ctry = int(bounds[1] - bounds[0])
    if n_null_ctry:
        warn(f"sim_bm25_word: {n_null_ctry:,} pairs with a null country -> NaN")
    n_offcountry = 0
    for k, c in enumerate(countries):
        idx = order[bounds[k + 1]:bounds[k + 2]]   # ascending positions of this country's pairs
        if not len(idx):
            continue
        tc = time.time()
        prow_c = np.flatnonzero(pc.equal(pool_ctry, pa.scalar(c, pa.large_string())).to_numpy(zero_copy_only=False))
        if not len(prow_c):
            warn(f"sim_bm25_word: country {c!r} has no pool records -> {len(idx):,} pairs NaN")
            continue
        loc = np.full(len(pool_ids), -1, dtype=np.int32)
        loc[prow_c] = np.arange(len(prow_c), dtype=np.int32)
        q_all, p_all = s1r[idx], pr[idx]
        d_all = np.where(p_all >= 0, loc[np.maximum(p_all, 0)], -1)
        n_offcountry += int(((p_all >= 0) & (d_all < 0)).sum())
        ok = (q_all >= 0) & (d_all >= 0)
        pos, d, q = idx[ok], d_all[ok], q_all[ok]
        del loc, q_all, p_all, d_all, ok
        if not len(pos):
            continue
        present = np.zeros(len(s1_ids), dtype=bool)
        present[q] = True
        uq = np.flatnonzero(present)                      # S1 rows used as queries, ascending
        qi = (np.cumsum(present, dtype=np.int64) - 1)[q]  # pair -> query row
        del present, q
        # pool side: every S2+S3 record of the country (tokenised in forked workers; no threads alive)
        t = time.time()
        X, vocab = count_matrix(pool_text.take(pa.array(prow_c)), args.workers, args.tok_part_rows)
        W, df, N, avgdl = bm25_weights(X, args.k1, args.b)
        del X
        t_pool = time.time() - t
        # query side: the S1 records of this country's pairs
        t = time.time()
        XQ, qvocab = count_matrix(s1_text.take(pa.array(uq)), args.workers, args.tok_part_rows)
        Qb, self_score = query_side(XQ, qvocab, vocab, df, N, avgdl, args.k1, args.b)
        del XQ, qvocab, vocab, df
        t_q = time.time() - t
        # pair scores: row-wise sparse dot products, sub-chunks in a thread pool
        t = time.time()
        sc = np.empty(len(pos), dtype=np.float64)
        step = max(1, -(-min(args.chunk_pairs, len(pos)) // args.workers))
        with ThreadPoolExecutor(args.workers) as ex:
            for lo in range(0, len(pos), args.chunk_pairs):
                hi = min(lo + args.chunk_pairs, len(pos))
                futs = [ex.submit(_bm25_block, W, Qb, d, qi, s, min(s + step, hi), sc) for s in range(lo, hi, step)]
                for f in futs:
                    f.result()
        ss = self_score[qi]
        score[pos] = sc
        with np.errstate(divide="ignore", invalid="ignore"):
            norm[pos] = np.where(ss > 0, sc / np.where(ss > 0, ss, 1.0), np.nan)
        t_s = time.time() - t
        log(f"   {c}: {len(idx):,} pairs; pool {N:,} docs, vocab {W.shape[1]:,}, nnz {W.nnz:,}, avgdl {avgdl:.2f} "
            f"({t_pool:.1f}s); {len(uq):,} queries ({t_q:.1f}s); scoring {_rate(len(pos), t_s)}; "
            f"country total {time.time() - tc:.1f}s")
        del W, Qb, self_score, sc, ss, pos, d, qi, uq, prow_c
        gc.collect()
    if n_offcountry:
        warn(f"sim_bm25_word: {n_offcountry:,} pairs whose candidate is not a pool record of the pair's country -> NaN")
    log(f"<< sim_bm25_word: {_rate(keys.n, time.time() - ts)} (stage total)")
    return {BM25_COLS[0]: score, BM25_COLS[1]: norm}


# ----------------------------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------------------------
def write_output(src: str, dst: str, new_cols: dict, batch_rows: int) -> None:
    pf = pq.ParquetFile(src)
    base = pf.schema_arrow
    names = base.names
    fields = list(base)
    for c in new_cols:
        f = pa.field(c, pa.float32())
        if c in names:
            fields[names.index(c)] = f
        else:
            fields.append(f)
    schema = pa.schema(fields, metadata=base.metadata)
    pos = {c: schema.get_field_index(c) for c in new_cols}
    tmp = dst + ".tmp"
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    off = 0
    try:
        for batch in pf.iter_batches(batch_size=batch_rows):
            m = batch.num_rows
            arrays = list(batch.columns)
            for c, v in new_cols.items():
                a = pa.array(v[off:off + m], type=pa.float32())
                if pos[c] < len(arrays):
                    arrays[pos[c]] = a
                else:
                    arrays.append(a)
            writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
            off += m
    except BaseException:
        writer.close()
        os.remove(tmp)
        raise
    writer.close()
    if off != pf.metadata.num_rows or any(len(v) != off for v in new_cols.values()):
        os.remove(tmp)
        raise RuntimeError(f"row count mismatch while writing: {off} vs {pf.metadata.num_rows}")
    os.replace(tmp, dst)


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--cands", required=True, help="candidate pairs parquet (src/blocking.py output)")
    p.add_argument("--out", required=True, help="output parquet (may equal --cands; written via a temp file)")
    p.add_argument("--norm-dir", required=True, help="DIR/{s1,s2,s3}.parquet or {t1,t2,t3}.parquet")
    p.add_argument("--split", choices=list(TABLES), default="train")
    p.add_argument("--emb-dir", default=None, help="EMB/e5_{variant}/{table}.npy + {table}_ids.parquet")
    p.add_argument("--emb-variants", default="full,name", help="comma-separated e5 variants")
    p.add_argument("--bm25", action="store_true", help="add sim_bm25_word and sim_bm25_word_norm")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p.add_argument("--in-memory", action=argparse.BooleanOptionalAction, default=True,
                   help="read the embedding arrays fully into RAM (else np.load mmap_mode='r')")
    p.add_argument("--chunk-pairs", type=int, default=2_000_000)
    p.add_argument("--block-rows", type=int, default=4096, help="pairs per embedding thread task")
    p.add_argument("--batch-rows", type=int, default=1_000_000, help="rows per output write batch")
    p.add_argument("--tok-part-rows", type=int, default=100_000,
                   help="min texts per forked CountVectorizer part (fewer texts -> tokenised in-process)")
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)
    a = p.parse_args(argv)
    if not a.emb_dir and not a.bm25:
        p.error("nothing to do: give --emb-dir and/or --bm25")
    a.emb_variants = [v.strip() for v in a.emb_variants.split(",") if v.strip()]
    a.workers = max(1, a.workers)
    a.chunk_pairs = max(1, a.chunk_pairs)
    a.block_rows = max(1, a.block_rows)
    return a


def main(argv=None) -> dict:
    args = parse_args(argv)
    t_all = time.time()
    log(f"config: {vars(args)}")
    t = time.time()
    keys = Keys(args.cands, need_country=args.bm25)
    timings = {"keys": time.time() - t}
    log(f"keys: {keys.n:,} pairs, {len(keys.s1_vals):,} unique S1 ids, {len(keys.cand_vals):,} unique "
        f"candidates, countries {keys.ctry_vals.to_pylist()} ({_rate(keys.n, timings['keys'])})")
    new_cols: dict = {}
    if args.emb_dir:
        t = time.time()
        new_cols.update(run_embeddings(keys, args))
        timings["embeddings"] = time.time() - t
    if args.bm25:
        t = time.time()
        new_cols.update(run_bm25(keys, args))
        timings["bm25"] = time.time() - t
    t = time.time()
    n = keys.n
    del keys
    gc.collect()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_output(args.cands, args.out, new_cols, args.batch_rows)
    timings["write"] = time.time() - t
    log(f"write: {_rate(n, timings['write'])} -> {args.out}")
    for c, v in new_cols.items():
        fin = np.isfinite(v)
        log(f"   {c}: NaN {int((~fin).sum()):,}" + (f", mean {v[fin].mean():.4f}" if fin.any() else ""))
    total = time.time() - t_all
    log("stage summary: " + ", ".join(f"{k} {v:.1f}s ({n / max(v, 1e-9):,.0f} pairs/s)" for k, v in timings.items())
        + f"; TOTAL {total:.1f}s ({n / max(total, 1e-9):,.0f} pairs/s), peak rss {_peak_gb():.2f} GB")
    return {"n_pairs": n, "columns": list(new_cols), "timings_s": timings, "total_s": total}


if __name__ == "__main__":
    main()
