"""Level-2 CONTEXT model (stacking) over out-of-fold level-1 probabilities.

    # 1) level-2 feature table (universe rows)
    python -m src.stack feats --l1 ROOT/models/dg_ft_ce/oof.parquet --norm-dir ROOT/norm_v2 --gt ROOT/parquet/gt.parquet \
        --folds-file ROOT/models/lgb_dense_spot/folds.parquet --vendor DIR/vendor_noce_all.parquet,DIR/vendor_noce_noex.parquet \
        --univ-feats DIR/univ_feats.parquet --out-dir OUT
    # 2) level-2 variants (k-fold or leave-one-country-out)
    python -m src.stack train --feats OUT/l2_feats.parquet --gt ... --out-dir OUT --variants 'L0=base;LA=base,a;...'
    python -m src.stack train --feats OUT/l2_feats.parquet --gt ... --out-dir OUT --holdout US --variants ...

Level 1 (input --l1): one row per universe pair with s1_id, cand_id, label, fold, and the level-1 probability
(column --l1-col, default 'raw'): OOF for the training rows; for a leave-one-country-out level 1 (--holdout at
train time) the held-out country's rows hold the mean of the level-1 fold models.

Leak-free protocol
  * Every level-1 probability used is out-of-sample for its own S1 (OOF, or a model that never saw that S1).
  * p1 = calibrated level-1 prob used by the context features: for a row of fold k, isotonic fit on the OOF of the
    OTHER training folds only (per-fold, so no row's own label enters its features); held-out-country rows: isotonic
    fit on all training-country OOF.
  * Level 2 uses the SAME fold assignment as level 1: fold model k trains on rows of the other folds (early stopping
    on 10% of THEIR S1), predicts fold k. Held-out country (--holdout): mean of the fold models, nothing tuned on it.
  * Gate: level 2 scores only rows with level-1 prob >= --gate (fixed a priori, 1e-3); other rows keep the level-1
    calibrated probability (dg_ft_ce: 9.52M of 11.15M rows, 398 of 1,000,982 true pairs).
  * Final: isotonic on level-2 OOF (training rows only) -> expected-F0.5 decode + one-parent -> macro F0.5 over ALL
    evaluated S1 (train_matcher.evaluate). The level-1 baseline is recomputed by the same harness.

Feature groups (all label-free functions of level-1 probabilities and of the records)
  base : l1_logit, p1
  a    : S1-side - rank, #cands, best other p1, margin, sum/#>0.1/#>0.5/#>0.9 of the other candidates, top p1,
         expected-F0.5 decoder on p1 (chosen k, row selected, row position - k, expected F)
  d    : source - S2 flag, #>0.5 / sum / rank of the other candidates of the SAME source and of the other source
  c    : cluster coherence vs the S1's OTHER confident candidates (siblings: p1 > 0.5), from the normalised
         records: house-number agreement/shift, street agreement, name/address tokens absent from S1 and from
         every sibling, near-exact copies of S1, similarity to siblings (see COH_FEATURES)
  b    : vendor-side competition over ALL S1 of the table (src/stack_l1.py vendor_*.parquet, tag 'all')
  bx   : same, competitors from the --exclude-s1 S1 ignored (tag 'noex')
  bm   : density-robust part of b (best other claim, margin): no counts/sums, which scale with the S1 table size
  n    : own probability of the vendor-side scorer (e.g. the CE-free level 1: a second opinion)
  e    : empty-address flags of the candidate and of the S1 (80-88% of the level-1 uncertain rows have an empty
         candidate address)
  bu   : DIAGNOSTIC ONLY (not shippable): vendor-side competition among universe S1 only, from p1
  f    : top level-1 features (src/stack_l1.py univ_feats.parquet)
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.decode import decode_arrays  # noqa: E402
from src.features import log  # noqa: E402
from src.normalize import country_key  # noqa: E402
from src.train_matcher import EvalContext, evaluate, one_parent, read_gt  # noqa: E402

A_FEATURES = ["s_n", "s_rank", "s_best_other", "s_margin", "s_sum_other", "s_n10_other", "s_n50_other",
              "s_n90_other", "s_top1", "dec_k", "dec_sel", "dec_pos", "dec_expf"]
D_FEATURES = ["is_s2", "src_n50_same", "src_sum_same", "src_rank_same", "src_n50_oth", "src_sum_oth"]
COH_FEATURES = ["c_nsib", "c_stno_absdiff", "c_stno_eq_s1", "c_sib_stno_agree_s1", "c_stno_share_sib",
                "c_street_share_sib", "c_ntok_in_s1", "c_ntok_in_s1sib", "c_extra_n", "c_extra_uniq",
                "c_extra_shared", "c_missing_n", "c_sib_extra_mean", "c_sib_missing_mean", "c_addr_extra_n",
                "c_addr_extra_uniq", "c_sib_addr_extra_mean", "c_near_self", "c_near_sib_any", "c_near_n_other",
                "c_max_sib_name", "c_mean_sib_name", "c_max_sib_addr"]
E_FEATURES = ["e_cand_addr_empty", "e_s1_addr_empty"]
BU_FEATURES = ["vu_best_other", "vu_n_other", "vu_margin"]
VS_SUFFIX = ["best_other", "sum_other", "n_other", "n50_other", "margin", "share"]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------------------------
# Level-1 input + per-fold calibration
# ----------------------------------------------------------------------------------------------
def load_l1(a) -> pl.DataFrame:
    names = set(pq.ParquetFile(a.l1).schema_arrow.names)
    cols = ["s1_id", "cand_id", "fold", a.l1_col] + [c for c in ("label", "in_u", "ck") if c in names]
    df = pl.read_parquet(a.l1, columns=cols)
    if "in_u" in df.columns:
        df = df.filter(pl.col("in_u")).drop("in_u")
    df = df.rename({a.l1_col: "l1"}).with_columns(pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8),
                                                  pl.col("l1").cast(pl.Float64))
    log(f"level 1 {a.l1} [{a.l1_col}]: {df.height:,} rows, {df.get_column('s1_id').n_unique():,} S1")
    return df


def attach_country_and_folds(a, df: pl.DataFrame) -> pl.DataFrame:
    """Country key per S1 (from the normalised S1 table) and the shared fold file (checked against level 1)."""
    s1 = pl.read_parquet(os.path.join(a.norm_dir, "s1.parquet"), columns=["entity_id", "country"]).rename(
        {"entity_id": "s1_id"}).with_columns(pl.col("s1_id").cast(pl.Utf8))
    s1 = s1.join(df.select("s1_id").unique(), on="s1_id", how="semi").unique("s1_id")
    ck_map = {c: country_key(c) for c in s1.get_column("country").fill_null("").unique().to_list()}
    s1 = s1.with_columns(pl.col("country").fill_null("").replace_strict(ck_map, return_dtype=pl.Utf8).alias("ck2"))
    df = df.join(s1.select("s1_id", "ck2"), on="s1_id", how="left")
    if "ck" in df.columns:
        bad = df.filter(pl.col("ck") != pl.col("ck2")).height
        assert bad == 0, f"country mismatch on {bad} rows"
        df = df.drop("ck")
    df = df.rename({"ck2": "ck"})
    folds = pl.read_parquet(a.folds_file).select(pl.col("s1_id").cast(pl.Utf8), pl.col("fold").cast(pl.Int8).alias("ff"))
    df = df.join(folds, on="s1_id", how="left")
    # level-1 fold must equal the shared fold file wherever level 1 has an OOF fold
    chk = df.filter(pl.col("fold") >= 0)
    bad = chk.filter(pl.col("fold").cast(pl.Int8) != pl.col("ff")).height
    assert bad == 0, f"{bad} rows: level-1 fold differs from {a.folds_file}"
    log(f"fold check vs {a.folds_file}: {chk.height:,} OOF rows identical")
    return df.with_columns(pl.col("ff").alias("fold")).drop("ff")


def per_fold_calibration(l1: np.ndarray, y: np.ndarray, fold: np.ndarray, is_tr: np.ndarray,
                         k_folds: int) -> np.ndarray:
    """p1: fold-k training rows -> isotonic fit on the OTHER training folds; non-training rows -> isotonic fit on
    all training rows."""
    from sklearn.isotonic import IsotonicRegression
    p1 = np.full(len(l1), np.nan)
    for k in range(k_folds):
        m_fit = is_tr & (fold != k)
        m_app = is_tr & (fold == k)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(l1[m_fit], y[m_fit])
        p1[m_app] = iso.predict(l1[m_app])
    rest = ~is_tr
    if rest.any():
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(l1[is_tr], y[is_tr])
        p1[rest] = iso.predict(l1[rest])
    return p1


# ----------------------------------------------------------------------------------------------
# Group a / d / bu (vectorised)
# ----------------------------------------------------------------------------------------------
def _best_other(col: str, over: str) -> pl.Expr:
    """max of ``col`` over the OTHER rows of the ``over`` group (null for single-row groups; ties handled)."""
    c = pl.col(col)
    top1 = c.max().over(over)
    n_top = (c == c.max()).sum().over(over)
    sec = c.filter(c < c.max()).max().over(over)
    n = pl.len().over(over)
    return (pl.when(n == 1).then(None)
            .when((c == top1) & (n_top > 1)).then(top1)
            .when(c == top1).then(sec)
            .otherwise(top1))


def s1_side(df: pl.DataFrame, workers: int) -> pl.DataFrame:
    """df: s1_id, cand_id, l1, p1, is_s2 (row order preserved)."""
    over = "s1_id"
    gt_ = lambda t: (pl.col("p1") > t).cast(pl.UInt32)  # noqa: E731
    df = df.with_columns(
        pl.len().over(over).cast(pl.Float32).alias("s_n"),
        pl.col("l1").rank("min", descending=True).over(over).cast(pl.Float32).alias("s_rank"),
        pl.col("p1").max().over(over).alias("s_top1"),
        _best_other("p1", over).alias("s_best_other"),
        (pl.col("p1").sum().over(over) - pl.col("p1")).alias("s_sum_other"),
        (gt_(0.1).sum().over(over) - gt_(0.1)).cast(pl.Float32).alias("s_n10_other"),
        (gt_(0.5).sum().over(over) - gt_(0.5)).cast(pl.Float32).alias("s_n50_other"),
        (gt_(0.9).sum().over(over) - gt_(0.9)).cast(pl.Float32).alias("s_n90_other"),
    ).with_columns((pl.col("p1") - pl.col("s_best_other")).alias("s_margin"))
    # expected-F0.5 decoder on p1 (per S1, no one-parent: S1-local, label-free)
    codes = df.get_column("s1_id").cast(pl.Categorical).to_physical().to_numpy()
    r = decode_arrays(codes, df.get_column("p1").to_numpy(), method="expected_f", n_jobs=workers)
    ent_pos = pd.Index(r.entity_ids).get_indexer(codes)
    df = df.with_columns(pl.Series("dec_k", r.k[ent_pos].astype(np.float32)),
                         pl.Series("dec_sel", r.selected.astype(np.float32)),
                         pl.Series("dec_expf", r.expected_f05[ent_pos].astype(np.float32)))
    df = df.with_columns((pl.col("s_rank") - pl.col("dec_k")).alias("dec_pos"))
    # source
    over2 = ["s1_id", "is_s2"]
    df = df.with_columns(
        (gt_(0.5).sum().over(over2) - gt_(0.5)).cast(pl.Float32).alias("src_n50_same"),
        (pl.col("p1").sum().over(over2) - pl.col("p1")).alias("src_sum_same"),
        pl.col("l1").rank("min", descending=True).over(over2).cast(pl.Float32).alias("src_rank_same"),
    ).with_columns(
        (pl.col("s_n50_other") - pl.col("src_n50_same")).alias("src_n50_oth"),
        (pl.col("s_sum_other") - pl.col("src_sum_same")).alias("src_sum_oth"),
    )
    # DIAGNOSTIC: vendor-side competition among universe S1 only (partial view, not shippable)
    df = df.with_columns(_best_other("p1", "cand_id").fill_null(0.0).alias("vu_best_other"),
                         (pl.len().over("cand_id") - 1).cast(pl.Float32).alias("vu_n_other"))
    df = df.with_columns((pl.col("p1") - pl.col("vu_best_other")).alias("vu_margin"))
    return df


# ----------------------------------------------------------------------------------------------
# Group c: cluster coherence (Python, multiprocess over S1 chunks)
# ----------------------------------------------------------------------------------------------
_NEAR = 95.0


def _num(s: str):
    try:
        return int(s)
    except (TypeError, ValueError):
        digits = "".join(ch for ch in (s or "") if ch.isdigit())
        return int(digits) if digits and len(digits) < 9 else None


def _coh_chunk(payload):
    """payload: list of (s1_rec, rows); s1_rec = (ntok list, stno, street, atok list, name, astr);
    rows = list of (row_idx, p1, ntok list, stno, street, atok list, name, astr). Returns (idx array, feature matrix)."""
    from rapidfuzz import fuzz
    ratio, tset, tsort = fuzz.ratio, fuzz.token_set_ratio, fuzz.token_sort_ratio
    nan = float("nan")
    out_idx, out = [], []
    for s1_rec, rows in payload:
        s_nt, s_stno, s_street, s_at, s_name, s_astr = s1_rec
        s_nt, s_at = set(s_nt or ()), set(s_at or ())
        s_num = _num(s_stno) if s_stno else None
        R = []
        for (idx, p1, nt, stno, street, at, name, astr) in rows:
            nt, at = set(nt or ()), set(at or ())
            near = (bool(name) and bool(s_name) and ratio(name, s_name) >= _NEAR
                    and ((not astr and not s_astr) or (bool(astr) and bool(s_astr) and tsort(astr, s_astr) >= _NEAR)))
            R.append((idx, p1, nt, stno or "", street or "", at, name or "", astr or "", near,
                      nt - s_nt, s_nt - nt, at - s_at))
        conf = [i for i, r in enumerate(R) if r[1] > 0.5]
        n_near_total = sum(1 for r in R if r[8])
        for i, r in enumerate(R):
            idx, p1, nt, stno, street, at, name, astr, near, extra, miss, aextra = r
            sibs = [R[j] for j in conf if j != i]
            ns = len(sibs)
            c_num = _num(stno) if stno else None
            absdiff = math.log1p(abs(c_num - s_num)) if (c_num is not None and s_num is not None) else nan
            eq_s1 = (1.0 if stno == s_stno else 0.0) if (stno and s_stno) else -1.0
            sib_st = [q for q in sibs if q[3]]
            agree_s1 = (sum(1 for q in sib_st if q[3] == s_stno) / len(sib_st)) if (s_stno and sib_st) else nan
            share_st = (sum(1 for q in sib_st if q[3] == stno) / len(sib_st)) if (stno and sib_st) else nan
            sib_str = [q for q in sibs if q[4]]
            share_street = (sum(1 for q in sib_str if ratio(q[4], street) >= 90) / len(sib_str)) \
                if (street and sib_str) else nan
            union_nt = set().union(*[q[2] for q in sibs]) if sibs else set()
            union_at = set().union(*[q[5] for q in sibs]) if sibs else set()
            nn = len(nt)
            in_s1 = len(nt & s_nt) / nn if nn else nan
            in_s1sib = len(nt & (s_nt | union_nt)) / nn if nn else nan
            extra_uniq = len(extra - union_nt)
            if ns:
                sib_extra_mean = sum(len(q[9]) for q in sibs) / ns
                sib_miss_mean = sum(len(q[10]) for q in sibs) / ns
                sib_aextra_mean = sum(len(q[11]) for q in sibs) / ns
                near_sib = 1.0 if any(q[8] for q in sibs) else 0.0
                nsims = [tset(name, q[6]) for q in sibs if name and q[6]]
                asims = [tset(astr, q[7]) for q in sibs if astr and q[7]]
                max_n = max(nsims) if nsims else nan
                mean_n = sum(nsims) / len(nsims) if nsims else nan
                max_a = max(asims) if asims else nan
            else:
                sib_extra_mean = sib_miss_mean = sib_aextra_mean = max_n = mean_n = max_a = nan
                near_sib = 0.0
            out_idx.append(idx)
            out.append((ns, absdiff, eq_s1, agree_s1, share_st, share_street, in_s1, in_s1sib, len(extra), extra_uniq,
                        len(extra) - extra_uniq, len(miss), sib_extra_mean, sib_miss_mean, len(aextra),
                        len(aextra - union_at), sib_aextra_mean, 1.0 if near else 0.0, near_sib,
                        n_near_total - (1 if near else 0), max_n, mean_n, max_a,
                        0.0 if at else 1.0, 0.0 if s_at else 1.0))
    return (np.asarray(out_idx, dtype=np.int64),
            np.asarray(out, dtype=np.float32).reshape(-1, len(COH_FEATURES) + len(E_FEATURES)))


def coherence(a, df: pl.DataFrame, gate_mask: np.ndarray) -> np.ndarray:
    """Coherence features for the gated rows (others NaN). df: s1_id, cand_id, p1 (row order = output order)."""
    t = time.time()
    n = df.height
    M = np.full((n, len(COH_FEATURES) + len(E_FEATURES)), np.nan, dtype=np.float32)
    g = df.select("s1_id", "cand_id", "p1").with_row_index("_i").filter(pl.Series(gate_mask))
    s1_cols = {"entity_id": "s1_id", "name_tokens": "s_nt", "addr_street_number": "s_stno", "addr_street": "s_street",
               "addr_tokens_translit": "s_at", "name_core": "s_name"}
    s1 = pl.read_parquet(os.path.join(a.norm_dir, "s1.parquet"), columns=list(s1_cols)).rename(s1_cols)
    s1 = s1.with_columns(pl.col("s1_id").cast(pl.Utf8)).join(g.select("s1_id").unique(), on="s1_id", how="semi")
    s1 = s1.unique("s1_id").with_columns(pl.col("s_at").list.join(" ").alias("s_astr"))
    p_cols = {"entity_id": "cand_id", "name_translit_tokens": "c_nt", "addr_street_number": "c_stno",
              "addr_street": "c_street", "addr_tokens_translit": "c_at", "name_translit": "c_name"}
    want = g.select("cand_id").unique()
    pools = []
    for tname in a.pool_tables.split(","):
        p = pl.read_parquet(os.path.join(a.norm_dir, f"{tname.strip()}.parquet"), columns=list(p_cols)).rename(p_cols)
        pools.append(p.with_columns(pl.col("cand_id").cast(pl.Utf8)).join(want, on="cand_id", how="semi"))
    pool = pl.concat(pools).unique("cand_id").with_columns(pl.col("c_at").list.join(" ").alias("c_astr"))
    g = g.join(s1, on="s1_id", how="left").join(pool, on="cand_id", how="left").sort("s1_id", "_i")
    log(f"coherence: {g.height:,} gated rows, {s1.height:,} S1 records, {pool.height:,} pool records "
        f"({time.time() - t:.0f}s)")
    del s1, pool, pools

    # payload chunks by S1
    s1_ids = g.get_column("s1_id").to_numpy()
    bounds = np.flatnonzero(s1_ids[1:] != s1_ids[:-1]) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(s1_ids)]])
    per_chunk = 4000

    def payloads():
        for c0 in range(0, len(starts), per_chunk):
            lo, hi = int(starts[c0]), int(ends[min(c0 + per_chunk, len(starts)) - 1])
            sub = g.slice(lo, hi - lo)
            cols = {c: sub.get_column(c).to_list() for c in sub.columns}
            items = []
            i = 0
            m = hi - lo
            while i < m:
                j = i
                sid = cols["s1_id"][i]
                while j < m and cols["s1_id"][j] == sid:
                    j += 1
                s1_rec = (cols["s_nt"][i], cols["s_stno"][i], cols["s_street"][i], cols["s_at"][i], cols["s_name"][i],
                          cols["s_astr"][i])
                rows = [(cols["_i"][r], cols["p1"][r], cols["c_nt"][r], cols["c_stno"][r], cols["c_street"][r],
                         cols["c_at"][r], cols["c_name"][r], cols["c_astr"][r]) for r in range(i, j)]
                items.append((s1_rec, rows))
                i = j
            yield items

    done = 0
    with mp.get_context("fork").Pool(a.workers) as pool_:
        for idx, F in pool_.imap_unordered(_coh_chunk, payloads(), chunksize=1):
            M[idx] = F
            done += len(idx)
    log(f"coherence features: {done:,} rows in {time.time() - t:.0f}s")
    return M


# ----------------------------------------------------------------------------------------------
# feats command
# ----------------------------------------------------------------------------------------------
def cmd_feats(a) -> None:
    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    df = attach_country_and_folds(a, load_l1(a))
    df = df.with_columns(pl.col("cand_id").str.starts_with("S2-").cast(pl.Float32).alias("is_s2"))
    if "label" not in df.columns:
        raise SystemExit("level-1 parquet needs a label column")
    y = df.get_column("label").to_numpy().astype(np.int8)
    fold = df.get_column("fold").to_numpy()
    l1 = df.get_column("l1").to_numpy()
    hold = country_key(a.holdout) if a.holdout else None
    ck = df.get_column("ck").to_numpy()
    is_tr = (ck != hold) if hold else np.ones(len(df), dtype=bool)
    p1 = per_fold_calibration(l1, y, fold, is_tr, a.folds)
    df = df.with_columns(pl.Series("p1", p1), pl.Series("l1_logit", _logit(l1).astype(np.float32)))
    log(f"p1 (per-fold isotonic) done; holdout={hold}; train rows {int(is_tr.sum()):,}")
    df = s1_side(df, a.workers)
    log("S1-side / source / diagnostic vendor features done")
    gate = l1 >= a.gate
    log(f"gate l1 >= {a.gate}: {int(gate.sum()):,} of {len(gate):,} rows, positives {int(y[gate].sum()):,} of "
        f"{int(y.sum()):,}")
    if not a.no_coherence:
        C = coherence(a, df, gate)
        df = df.with_columns([pl.Series(f, C[:, j]) for j, f in enumerate(COH_FEATURES + E_FEATURES)])
    for vp in [v for v in (a.vendor or "").split(",") if v.strip()]:
        v = pl.read_parquet(vp)
        n0 = df.height
        df = df.join(v, on=["s1_id", "cand_id"], how="left")
        assert df.height == n0
        miss = df.filter(pl.col(v.columns[2]).is_null()).height
        log(f"vendor features {vp}: {len(v.columns) - 2} columns, {miss:,} universe rows without a match")
        for tag in ("all", "noex"):
            if f"vs_{tag}_own" in v.columns:   # column-normalised claim: own / (own + other S1 claims)
                own, oth = pl.col(f"vs_{tag}_own"), pl.col(f"vs_{tag}_sum_other")
                df = df.with_columns((own / (own + oth + 1e-6)).cast(pl.Float32).alias(f"vs_{tag}_share"))
    if a.univ_feats:
        f = pl.read_parquet(a.univ_feats)
        n0 = df.height
        df = df.join(f, on=["s1_id", "cand_id"], how="left")
        assert df.height == n0
        log(f"level-1 features {a.univ_feats}: {len(f.columns) - 2} columns, "
            f"{df.filter(pl.col(f.columns[2]).is_null()).height:,} rows without a match")
    df = df.with_columns(pl.Series("gate", gate))
    df.write_parquet(os.path.join(a.out_dir, "l2_feats.parquet"), compression="zstd")
    log(f"l2_feats.parquet: {df.height:,} rows x {df.width} columns ({time.time() - t0:.0f}s)")


# ----------------------------------------------------------------------------------------------
# train command
# ----------------------------------------------------------------------------------------------
def group_cols(groups: list, cols: list) -> list:
    out = []
    for g in groups:
        if g == "base":
            out += ["l1_logit", "p1"]
        elif g == "a":
            out += A_FEATURES
        elif g == "d":
            out += D_FEATURES
        elif g == "c":
            out += COH_FEATURES
        elif g == "ca":   # coherence, address part (house number / street / address tokens)
            out += [f for f in COH_FEATURES if ("stno" in f or "street" in f or "addr" in f)]
        elif g == "cn":   # coherence, name part (name tokens, near-exact copies, sibling name similarity)
            out += [f for f in COH_FEATURES if not ("stno" in f or "street" in f or "addr" in f)]
        elif g == "bu":
            out += BU_FEATURES
        elif g == "e":
            out += E_FEATURES
        elif g == "bm":   # vendor side, density-robust part only (top competitor / margin; no counts or sums)
            out += ["vs_all_best_other", "vs_all_margin"]
        elif g in ("b", "bx"):
            tag = "all" if g == "b" else "noex"
            out += [f"vs_{tag}_{s}" for s in VS_SUFFIX]
        elif g == "n":
            out += ["vs_all_own"]
        elif g == "f":
            out += [c for c in cols if c.startswith("f1_")]
        else:
            raise SystemExit(f"unknown feature group {g}")
    miss = [c for c in out if c not in cols]
    if miss:
        raise SystemExit(f"feature table lacks {miss}")
    return list(dict.fromkeys(out))


def _eval_ctx(df: pl.DataFrame, rows: np.ndarray, truth: dict, groups: dict, workers: int) -> EvalContext:
    """EvalContext over df rows (s1_row / pool_row = integer codes of s1_id / cand_id: one-parent across S1)."""
    sub = df.select("s1_id", "cand_id", "is_s2")
    s1c = sub.get_column("s1_id").cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    pc_ = sub.get_column("cand_id").cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    feats = pd.DataFrame({"s1_row": s1c, "pool_row": pc_, "is_s2": sub.get_column("is_s2").to_numpy()})
    feats["s1_id"] = pd.Series(pd.arrays.ArrowExtensionArray(sub.get_column("s1_id").to_arrow().cast(pa.large_string())))
    feats["cand_id"] = pd.Series(pd.arrays.ArrowExtensionArray(sub.get_column("cand_id").to_arrow().cast(pa.large_string())))
    ns = SimpleNamespace(min_prob=0.0, max_k=None, workers=workers)
    y = df.get_column("label").to_numpy().astype(np.int8)
    return EvalContext(feats, rows, y, truth, groups, ns)


def ext_score(ctx: EvalContext, probs: np.ndarray, ext_best: np.ndarray | None):
    """Decode + one-parent among the evaluated S1 + (test-time emulation) drop a selected pair when an S1 OUTSIDE
    the evaluated set claims the same vendor with a higher calibrated probability. Returns (macro F0.5, scores)."""
    r = decode_arrays(ctx.s1_rows, probs, method="expected_f", n_jobs=ctx.a.workers)
    sel = one_parent(r.selected, ctx.pool_rows, probs)
    if ext_best is not None:
        sel &= ~(ext_best > probs)
    s, _, _, sc = ctx.score_mask(sel, probs, apply_one_parent=False)
    return s, sc


def paired_delta(sc_new: pd.DataFrame, sc_ref: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    d = (sc_new["f05"] - sc_ref.loc[sc_new.index, "f05"]).to_numpy()
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"delta": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n_better": int((d > 1e-12).sum()), "n_worse": int((d < -1e-12).sum())}


def cmd_train(a) -> None:
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    t0 = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    df = pl.read_parquet(a.feats)
    cols = df.columns
    hold = country_key(a.holdout) if a.holdout else None
    y = df.get_column("label").to_numpy().astype(np.int8)
    fold = df.get_column("fold").to_numpy().astype(np.int16)
    ck = df.get_column("ck").to_numpy()
    gate = df.get_column("gate").to_numpy()
    l1 = df.get_column("l1").to_numpy()
    is_tr = (ck != hold) if hold else np.ones(len(df), dtype=bool)
    is_ev = (ck == hold) if hold else is_tr
    # truth / groups
    gt = read_gt(a.gt)
    s1_ck = df.select("s1_id", "ck").unique("s1_id")
    groups = dict(s1_ck.iter_rows())
    gsub = gt.join(s1_ck.select("s1_id"), on="s1_id", how="inner")
    truth_all = {s: set(m or ()) for s, m in zip(gsub.get_column("s1_id").to_list(), gsub.get_column("matched").to_list())}
    ev_rows = np.flatnonzero(is_ev)
    ctx = _eval_ctx(df, ev_rows, {s: v for s, v in truth_all.items() if (groups.get(s) == hold if hold else True)},
                    groups, a.workers)
    tr_rows = np.flatnonzero(is_tr)
    ctx_tr = _eval_ctx(df, tr_rows, {s: v for s, v in truth_all.items() if groups.get(s) != hold}, groups,
                       a.workers) if hold else ctx
    res_path = os.path.join(a.out_dir, f"results{'_' + hold if hold else ''}.jsonl")
    ext = {}   # tag -> per-evaluated-row best external claim probability (-1 = none)
    if a.ext_claims:
        cl0 = pl.read_parquet(a.ext_claims)
        for tag, cl in (("ext1p", cl0), ("ext1p_noex", cl0.filter(~pl.col("excl")) if "excl" in cl0.columns else None)):
            if cl is None or (tag == "ext1p_noex" and cl.height == cl0.height):
                continue
            cl = cl.group_by("cand_id").agg(pl.col("p").max().alias("ext_p"))
            eb = df.select("cand_id").join(cl, on="cand_id", how="left", maintain_order="left")
            ext[tag] = eb.get_column("ext_p").fill_null(-1.0).to_numpy()[ev_rows]
            log(f"external claims [{tag}] {a.ext_claims}: {cl.height:,} vendors claimed outside the evaluated set; "
                f"{int((ext[tag] >= 0).sum()):,} evaluated rows share a claimed vendor")

    def write(line):
        with open(res_path, "a") as fh:
            fh.write(json.dumps(line, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")

    # level-1 baseline through the same harness: isotonic on training-row OOF (all folds) -> decode
    iso1 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(l1[is_tr], y[is_tr])
    cal1 = iso1.predict(l1)
    base = evaluate("L1_baseline", "level-1 probabilities, isotonic on training OOF (train_matcher protocol)", ctx,
                    cal1[ev_rows], l1[ev_rows], sweep=False)
    base_sc = ctx.decode(cal1[ev_rows])[3]
    line = {"variant": "L1_baseline", "holdout": hold, "macro_f05": base["macro_f05"], "pair_cal": base["pair_cal"],
            "breakdown": base["breakdown"], "per_source": base["per_source"]}
    base_ext_sc = {}
    for tag, eb in ext.items():
        line[f"macro_f05_{tag}"], base_ext_sc[tag] = ext_score(ctx, cal1[ev_rows], eb)
        log(f"L1_baseline with external one-parent claims [{tag}]: {line[f'macro_f05_{tag}']:.5f}")
    if hold:
        line["train_oof_macro_f05"] = ctx_tr.decode(cal1[tr_rows])[0]
    write(line)

    # level-2 rows = gated rows; inner early-stopping split over S1 (seed + 1, like train_matcher)
    gidx = np.flatnonzero(gate)
    s1codes = df.get_column("s1_id").cast(pl.Categorical).to_physical().to_numpy()[gidx]
    _, inv = np.unique(s1codes, return_inverse=True)
    inner = (np.random.default_rng(a.seed + 1).random(inv.max() + 1) < 0.1)[inv]
    g_tr, g_ev, g_fold, g_y = is_tr[gidx], is_ev[gidx], fold[gidx], y[gidx]

    for spec in [v for v in a.variants.split(";") if v.strip()]:
        name, grp = spec.split("=")
        fc = group_cols([g.strip() for g in grp.split(",")], cols)
        t = time.time()
        X = df.select(fc)[gidx].to_pandas().astype(np.float32)
        params = dict(objective="binary", learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_data_in_leaf,
                      feature_fraction=a.feature_fraction, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                      max_bin=255, num_threads=a.workers, verbose=-1, seed=a.seed, metric="binary_logloss")
        oof = np.full(len(gidx), np.nan)
        mean_ev = np.zeros(len(gidx))
        its, imps = [], []
        for k in range(a.folds):
            tr_all = np.flatnonzero(g_tr & (g_fold != k))
            va = tr_all[inner[tr_all]]
            tr = tr_all[~inner[tr_all]]
            te = np.flatnonzero(g_tr & (g_fold == k))
            dtr = lgb.Dataset(X.iloc[tr], label=g_y[tr], free_raw_data=True)
            dva = lgb.Dataset(X.iloc[va], label=g_y[va], reference=dtr)
            b = lgb.train(params, dtr, num_boost_round=a.rounds, valid_sets=[dva], valid_names=["val"],
                          callbacks=[lgb.early_stopping(a.early_stop, verbose=False)])
            its.append(int(b.best_iteration))
            imps.append(b.feature_importance("gain"))
            if a.save_models:
                b.save_model(os.path.join(a.out_dir, f"l2_{name}{'_' + hold if hold else ''}_fold{k}.txt"),
                             num_iteration=b.best_iteration)
            oof[te] = b.predict(X.iloc[te], num_iteration=b.best_iteration, num_threads=a.workers)
            if hold:
                evg = np.flatnonzero(g_ev)
                mean_ev[evg] += b.predict(X.iloc[evg], num_iteration=b.best_iteration, num_threads=a.workers) / a.folds
            log(f"   [{name}] fold {k + 1}/{a.folds}: fit {len(tr):,} rows, best_iter {b.best_iteration}")
        trg = np.flatnonzero(g_tr)
        iso2 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof[trg], g_y[trg])
        if a.save_models:
            import pickle
            tag = f"{name}{'_' + hold if hold else ''}"
            with open(os.path.join(a.out_dir, f"l2_{tag}_calibrator.pkl"), "wb") as fh:
                pickle.dump({"iso_l2": iso2, "iso_l1": iso1}, fh)
            with open(os.path.join(a.out_dir, f"l2_{tag}_features.json"), "w") as fh:
                json.dump({"features": fc, "groups": grp, "gate": "l1 >= gate of the feats step", "holdout": hold,
                           "best_iterations": its, "params": params}, fh, indent=1)
        final = cal1.copy()                       # non-gated rows keep the level-1 calibrated probability
        raw2 = l1.copy()
        final[gidx[trg]] = iso2.predict(oof[trg])
        raw2[gidx[trg]] = oof[trg]
        if hold:
            evg = np.flatnonzero(g_ev)
            final[gidx[evg]] = iso2.predict(mean_ev[evg])
            raw2[gidx[evg]] = mean_ev[evg]
        r = evaluate(name, f"level 2 [{grp}] ({len(fc)} features), same folds, isotonic on level-2 OOF, "
                           f"expected-F0.5 + one-parent", ctx, final[ev_rows], raw2[ev_rows], sweep=False)
        sc = ctx.decode(final[ev_rows])[3]
        imp = pd.Series(np.mean(imps, axis=0), index=fc)
        imp = (100 * imp / max(imp.sum(), 1e-12)).sort_values(ascending=False)
        line = {"variant": name, "groups": grp, "holdout": hold, "n_features": len(fc), "macro_f05": r["macro_f05"],
                "baseline_f05": base["macro_f05"], "delta_vs_baseline": paired_delta(sc, base_sc),
                "best_iterations": its, "pair_cal": r["pair_cal"], "per_source": r["per_source"],
                "breakdown": r["breakdown"], "importance_top": imp.head(25).round(3).to_dict(),
                "seconds": round(time.time() - t, 1)}
        if hold:
            line["train_oof_macro_f05"] = ctx_tr.decode(final[tr_rows])[0]
        for tag, eb in ext.items():
            line[f"macro_f05_{tag}"], sc_e = ext_score(ctx, final[ev_rows], eb)
            line[f"delta_{tag}"] = paired_delta(sc_e, base_ext_sc[tag])
            log(f"   [{name}] with external one-parent claims [{tag}]: {line[f'macro_f05_{tag}']:.5f} "
                f"(delta vs baseline [{tag}] {line[f'delta_{tag}']['delta']:+.5f}, CI {line[f'delta_{tag}']['ci95']})")
        write(line)
        log(f"RESULT {name} [{grp}] holdout={hold}: macro F0.5 {r['macro_f05']:.5f} vs level-1 {base['macro_f05']:.5f} "
            f"(delta {line['delta_vs_baseline']['delta']:+.5f}, 95% CI {line['delta_vs_baseline']['ci95']}); "
            f"top features {list(imp.head(8).round(2).items())} [{time.time() - t:.0f}s]")
        if a.save_oof:
            pq.write_table(pa.table({"s1_id": df.get_column("s1_id").to_arrow(), "cand_id": df.get_column("cand_id").to_arrow(),
                                     "label": pa.array(y), "l2_raw": pa.array(raw2.astype(np.float32)),
                                     "l2_cal": pa.array(final.astype(np.float32)), "fold": pa.array(fold.astype(np.int8))}),
                           os.path.join(a.out_dir, f"oof_{name}{'_' + hold if hold else ''}.parquet"), compression="zstd")
        del X
    log(f"train done in {time.time() - t0:.0f}s -> {res_path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("feats")
    f.add_argument("--l1", required=True)
    f.add_argument("--l1-col", default="raw")
    f.add_argument("--norm-dir", required=True)
    f.add_argument("--pool-tables", default="s2,s3")
    f.add_argument("--folds-file", required=True)
    f.add_argument("--folds", type=int, default=5)
    f.add_argument("--holdout", default=None)
    f.add_argument("--vendor", default=None, help="comma list of vendor_*.parquet (src/stack_l1.py)")
    f.add_argument("--univ-feats", default=None)
    f.add_argument("--gate", type=float, default=1e-3)
    f.add_argument("--no-coherence", action="store_true")
    f.add_argument("--workers", type=int, default=6)
    f.add_argument("--out-dir", required=True)
    t = sub.add_parser("train")
    t.add_argument("--feats", required=True)
    t.add_argument("--gt", required=True)
    t.add_argument("--holdout", default=None)
    t.add_argument("--variants", required=True, help="';'-separated NAME=group,group,...")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--lr", type=float, default=0.05)
    t.add_argument("--leaves", type=int, default=63)
    t.add_argument("--min-data-in-leaf", type=int, default=200)
    t.add_argument("--feature-fraction", type=float, default=0.8)
    t.add_argument("--rounds", type=int, default=3000)
    t.add_argument("--early-stop", type=int, default=100)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--save-oof", action="store_true")
    t.add_argument("--save-models", action="store_true", help="level-2 fold models + calibrators + feature list")
    t.add_argument("--ext-claims", default=None,
                   help="claims_<cfg>.parquet (src/stack_l1.py): test-time one-parent emulation (all claims, and "
                        "without the --exclude-s1 S1 claims when flagged)")
    t.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "feats":
        cmd_feats(a)
    else:
        cmd_train(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
