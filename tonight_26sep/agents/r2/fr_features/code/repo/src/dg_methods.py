"""Domain-generalisation (DG) methods for an unseen country, evaluated leave-one-country-out (LOCO).

Question: can a matcher trained on one country transfer better to a new country (France at test time) with
principled DG techniques?  Each ARM changes exactly one thing relative to V0 (the plain LOCO run of
src/train_matcher.py --holdout-country X on the same feature table):

  V0    baseline: raw features, unweighted rows, unconstrained LightGBM (re-run here, apples-to-apples)
  V0s1  V0 with LightGBM seed 1 (same inner split, same data): the training-noise yardstick for deltas
  A     per-country percentile features: every similarity / ratio / frequency / competition-gap feature
        (RANK_COLS) is replaced by its mid-rank percentile WITHIN the row's (S1) country over all candidate
        rows of that country (label-free; at test time computed on France's own unlabeled rows); -1 missing
        sentinels and NaN stay as they are; counts, flags and the categorical stay raw
  B     covariate-shift importance weighting: a cross-fitted LightGBM domain classifier (source rows = 0,
        target rows = 1, matcher features minus 'country', no labels) gives p = P(target | x); source rows are
        weighted w = p/(1-p) (p clipped to [--dc-pclip, 1 - --dc-pclip], normalised to mean 1, truncated at
        --dc-wmax, renormalised). Weights enter training, the early-stopping loss and the isotonic calibrator
  B2    B with the domain classifier restricted to DC_SEMANTIC (scale-free similarity scores): tests weighting
        on the similarity profile instead of on exact-value country fingerprints
  C     A + B (domain classifier and matcher on the percentile features)
  Af / As / Ac   A restricted to one feature group: frequencies (*_freq) / similarities (n_, a_, x_, sim_) /
        competition (c_*): which group carries A's effect
  D     monotone LightGBM: +1 on similarity / margin features, -1 on gap / rank / S1-frequency features
        (MONO_POS / MONO_NEG); on those features the -1 'missing' sentinel is recoded to NaN so the
        constraint does not force 'missing' below 'zero similarity'
  D0    control for D: the same -1 -> NaN recode, no constraints

Protocol per held-out country X (identical to train_matcher --holdout-country X, nothing tuned on X):
  5 fold models on the source country (shared fold file, same inner early-stopping split, same params),
  isotonic fit on source OOF, X scored by the mean of the 5 fold models, expected-F0.5 decode + one-parent,
  macro F0.5 over every evaluated S1 of X with the real labels. Diagnostics: predicted vs true empty rate,
  predicted vs true pairs per S1, pair precision / recall, target AUC, oracle-calibrated F0.5 (uses X
  labels, diagnostic only), logit-shift F0.5 sweep (diagnostic), source OOF F0.5.
  --mode kfold: the same arm on the in-country 5-fold CV of all evaluated S1 (the in-country cost).

Sub-commands
  prep    (light, on the box) row-aligned labels / folds / countries + truth for an existing feature cache
          (src/self_train.py save_feats format), with the universe rebuilt exactly as train_matcher does
  run     one arm, --holdouts India,US (LOCO) or --mode kfold; writes results.jsonl, per-S1 scores, target preds
  report  table of every arm vs V0 + paired bootstrap CI of the per-S1 F0.5 difference

    python -m src.dg_methods prep --cands ROOT/dense/train_cands_scored.parquet --norm-dir ROOT/norm \
        --pairs ROOT/parquet/pairs.parquet --gt ROOT/parquet/gt.parquet \
        --folds-file ROOT/models/lgb_dense_spot/folds.parquet --max-s1 300000 --eval-universe cands \
        --feats-cache ROOT/exp26/self_train/full/feats.feather --out-dir ROOT/exp26/dg_methods/prep
    python -m src.dg_methods run --arm A --prep-dir ROOT/exp26/dg_methods/prep \
        --feats-cache ROOT/exp26/self_train/full/feats.feather --holdouts India,US \
        --out-dir ROOT/exp26/dg_methods/runs/A --workers 12
    python -m src.dg_methods report --runs-dir ROOT/exp26/dg_methods/runs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features import feature_columns, log  # noqa: E402
from src.normalize import country_key  # noqa: E402
from src.train_matcher import (EvalContext, _as_arrow, _params, build_parser, evaluate,  # noqa: E402
                               load_or_make_folds, predict_raw, read_gt)

# ----------------------------------------------------------------------------------------------
# Feature groups (names of src/features.py)
# ----------------------------------------------------------------------------------------------
# -1 means "missing" (one side empty / not scored), not a similarity value
SENTINEL = ["n_ratio", "n_partial", "n_tsort", "n_tset", "n_wratio", "n_jw", "n_lev", "n_sp_ratio", "n_alt_best",
            "n_jac", "n_idf_jac", "a_jac", "a_idf_jac", "a_max_idf_shared", "a_tset", "a_num_jac", "a_loc_overlap",
            "a_street_ratio", "x_s1name_paddr", "x_pname_s1addr", "sim_name", "sim_nameaddr", "sim_addr", "sim_word",
            "sim_e5_full", "sim_e5_name", "sim_bm25_word", "sim_bm25_word_norm", "sim_ce", "sim_ce_rank",
            "sim_ce_gap"]
# DG-A: continuous similarity / ratio / frequency / competition-gap features -> per-country percentile
RANK_COLS = ["n_ratio", "n_partial", "n_tsort", "n_tset", "n_wratio", "n_jw", "n_lev", "n_sp_ratio", "n_alt_best",
             "n_jac", "n_idf_jac", "n_max_idf_shared",
             "a_jac", "a_idf_jac", "a_max_idf_shared", "a_tset", "a_num_jac", "a_loc_overlap", "a_street_ratio",
             "x_s1name_paddr", "x_pname_s1addr",
             "s1_name_freq", "s1_addr_freq", "pool_name_freq", "log_s1_name_freq", "log_s1_addr_freq",
             "log_pool_name_freq",
             "sim_name", "sim_nameaddr", "sim_addr", "sim_word", "sim_e5_full", "sim_e5_name", "sim_bm25_word",
             "sim_bm25_word_norm", "sim_ce", "sim_ce_gap",
             "c_base", "c_s1_gap", "c_s1_margin", "c_p_gap", "c_p_margin", "c_p_n_rel"]
# kept raw in A: token / candidate counts, ranks, three-state agreement flags, pool flags, from_reverse, is_s2,
# country (categorical)

# DG-D: directions that hold for every value of the other features
MONO_POS = ["n_ratio", "n_partial", "n_tsort", "n_tset", "n_wratio", "n_jw", "n_lev", "n_sp_ratio", "n_alt_best",
            "n_jac", "n_idf_jac", "n_max_idf_shared", "n_shared",
            "a_jac", "a_idf_jac", "a_max_idf_shared", "a_tset", "a_num_jac", "a_loc_overlap", "a_street_ratio",
            "sim_name", "sim_nameaddr", "sim_addr", "sim_word", "sim_e5_full", "sim_e5_name", "sim_bm25_word",
            "sim_bm25_word_norm", "sim_ce",
            "c_base", "c_s1_margin", "c_p_margin"]
MONO_NEG = ["c_s1_gap", "c_p_gap", "c_s1_rank", "c_p_rank", "sim_ce_rank", "sim_ce_gap",
            "s1_name_freq", "log_s1_name_freq", "s1_addr_freq", "log_s1_addr_freq"]
# left free: pool_name_freq (true vendors are copies of their S1, so several pool rows share a true name),
# three-state flags (-1 missing sits between 0 and 1), token counts, cross name-in-address ratios, pool flags

# DG-B2: domain classifier restricted to similarity scores that share one scale across countries (rapidfuzz
# ratios, embedding cosines, base score and its gaps). Excluded: per-million frequencies (a count of 1 maps to
# 1e6 / N_country, an exact country fingerprint), IDF-based scores (the unseen-token IDF ln(N+1)+1 is
# country-specific), BM25 (corpus-dependent scale), counts and flags.
DC_SEMANTIC = ["n_ratio", "n_partial", "n_tsort", "n_tset", "n_wratio", "n_jw", "n_lev", "n_sp_ratio", "n_jac",
               "a_jac", "a_tset", "a_num_jac", "a_street_ratio", "x_s1name_paddr", "x_pname_s1addr",
               "sim_e5_full", "sim_e5_name", "c_base", "c_s1_gap", "c_s1_margin"]

ARMS = {
    "V0": {},
    "V0s1": {"lgb_seed": 1},
    "A": {"rank": True},
    "B": {"weight": True},
    "B2": {"weight": True, "dc_cols": "semantic"},
    "C": {"rank": True, "weight": True},
    "Af": {"rank": True, "rank_group": "freq"},   # A restricted to the frequency features
    "As": {"rank": True, "rank_group": "sim"},    # A restricted to the n_/a_/x_/sim_ similarity features
    "Ac": {"rank": True, "rank_group": "comp"},   # A restricted to the competition features (c_*)
    "D": {"mono": True, "recode": True},
    "D0": {"recode": True},
}
SHIFTS = [-1.0, -0.5, 0.5, 1.0]


# ----------------------------------------------------------------------------------------------
# prep
# ----------------------------------------------------------------------------------------------
def _cache_checksum(s1_row: np.ndarray, pool_row: np.ndarray) -> int:
    return int((s1_row.astype(np.int64) * 1_000_003 + pool_row.astype(np.int64)).sum() % (1 << 61))


def prep(a) -> None:
    """Row-aligned (y, fold, ck) for the feature cache + truth of the evaluated S1 universe."""
    import pyarrow.feather as feather
    import pyarrow.parquet as pq

    from src.self_train import build_universe

    os.makedirs(a.out_dir, exist_ok=True)
    cands = pl.read_parquet(a.cands, columns=["s1_id"])
    s1_tab = pq.read_table(os.path.join(a.norm_dir, f"{a.s1_table}.parquet"), columns=["entity_id", "country"])
    gt = read_gt(a.gt)
    folds_df = load_or_make_folds(a, gt.get_column("s1_id").to_list())
    universe = build_universe(a, cands, s1_tab, gt, folds_df)
    del cands, s1_tab

    t = feather.read_table(a.feats_cache, columns=["s1_id", "cand_id", "s1_row", "pool_row"], memory_map=True)
    keys = pl.from_arrow(pa.table({"s1_id": t.column("s1_id"), "cand_id": t.column("cand_id")})).with_columns(
        pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8))
    cache_s1 = keys.select("s1_id").unique()
    n_u, n_c = universe.height, cache_s1.height
    n_both = cache_s1.join(universe.select("s1_id"), on="s1_id", how="semi").height
    log(f"universe {n_u:,} S1, feature cache {n_c:,} S1 ({keys.height:,} rows), in both {n_both:,}")
    if n_both != n_c or n_both != n_u:
        raise SystemExit("feature cache S1 set != rebuilt universe: the cache was built with other data flags")

    pairs = pl.read_parquet(a.pairs)
    pairs = pairs.rename({pairs.columns[0]: "s1_id", pairs.columns[1]: "cand_id"}).select(
        pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8))
    pairs = pairs.join(universe.select("s1_id"), on="s1_id", how="semi").unique()
    lab = (keys.with_row_index("_i")
           .join(pairs.with_columns(pl.lit(1, dtype=pl.Int8).alias("y")), on=["s1_id", "cand_id"], how="left")
           .join(universe.select("s1_id", "fold", "ck"), on="s1_id", how="left").sort("_i"))
    rowmeta = lab.select(pl.col("y").fill_null(0).cast(pl.Int8), pl.col("fold").fill_null(-9).cast(pl.Int8),
                         pl.col("ck").fill_null("").cast(pl.Categorical))
    rowmeta.write_parquet(os.path.join(a.out_dir, "rowmeta.parquet"))
    gsub = gt.join(universe.select("s1_id", "ck", "fold"), on="s1_id", how="inner")
    gsub.select("s1_id", "ck", "fold", "matched").write_parquet(os.path.join(a.out_dir, "truth.parquet"))
    info = {"n_rows": keys.height, "n_s1": n_u, "n_pos_rows": int(rowmeta.get_column("y").sum()),
            "gt_pairs": pairs.height, "by_country_s1": dict(universe.group_by("ck").len().iter_rows()),
            "checksum": _cache_checksum(t.column("s1_row").to_numpy(), t.column("pool_row").to_numpy()),
            "feats_cache": a.feats_cache, "freq_rate": os.environ.get("AMLC_FREQ_RATE", "0"),
            "config": {k: getattr(a, k) for k in ("cands", "norm_dir", "pairs", "gt", "folds_file", "max_s1",
                                                  "eval_universe", "seed")}}
    with open(os.path.join(a.out_dir, "prep.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    log(f"prep written to {a.out_dir}: {info}")


# ----------------------------------------------------------------------------------------------
# Feature transforms
# ----------------------------------------------------------------------------------------------
def pct_by_group(v: np.ndarray, grp: np.ndarray, sentinel: bool) -> np.ndarray:
    """Mid-rank percentile in (0, 1] of v within each group; NaN stays NaN, -1 stays -1 when ``sentinel``."""
    out = v.astype(np.float32, copy=True)
    for g in np.unique(grp):
        idx = np.flatnonzero(grp == g)
        x = v[idx]
        ok = ~np.isnan(x)
        if sentinel:
            ok &= x != -1.0
        if not ok.any():
            continue
        xi = x[ok]
        _, inv, cnt = np.unique(xi, return_inverse=True, return_counts=True)
        cum = np.cumsum(cnt)
        mid = (cum - (cnt - 1) / 2.0) / len(xi)
        o = out[idx]
        o[ok] = mid[inv].astype(np.float32)
        out[idx] = o
    return out


def rank_group(c: str) -> str:
    if c.endswith("_freq"):
        return "freq"
    if c.startswith("c_"):
        return "comp"
    return "sim"


def rank_transform(X: pd.DataFrame, grp: np.ndarray, group: str | None = None) -> pd.DataFrame:
    t = time.time()
    X = X.copy()
    cols = [c for c in RANK_COLS if c in X.columns and (group is None or rank_group(c) == group)]
    for c in cols:
        X[c] = pct_by_group(X[c].to_numpy(), grp, c in SENTINEL)
    log(f"   DG-A: {len(cols)} features -> per-country percentiles (group {group or 'all'}: {cols}) "
        f"({time.time() - t:.0f}s)")
    return X


def recode_missing(X: pd.DataFrame, cols: list) -> pd.DataFrame:
    X = X.copy()
    n = 0
    for c in cols:
        if c in X.columns and c in SENTINEL:
            v = X[c].to_numpy().copy()
            m = v == -1.0
            n += int(m.sum())
            v[m] = np.nan
            X[c] = v
    log(f"   recode: -1 sentinel -> NaN on {len([c for c in cols if c in SENTINEL and c in X.columns])} "
        f"features ({n:,} cells)")
    return X


def mono_vector(feat_cols: list) -> list:
    return [1 if c in MONO_POS else (-1 if c in MONO_NEG else 0) for c in feat_cols]


# ----------------------------------------------------------------------------------------------
# Domain classifier (DG-B / DG-C)
# ----------------------------------------------------------------------------------------------
def domain_weights(X: pd.DataFrame, src_rows: np.ndarray, tgt_rows: np.ndarray, s1r: np.ndarray, a,
                   only_cols: list | None = None) -> tuple:
    """Cross-fitted P(target | x) for every source row (S1-grouped splits, class-balanced training
    subsample), density-ratio weights w = p / (1 - p), clipped / normalised / truncated. Label-free."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    t = time.time()
    cols = [c for c in X.columns if c != "country" and (only_cols is None or c in only_cols)]
    rng = np.random.default_rng(a.seed + 7)
    u, inv = np.unique(s1r, return_inverse=True)
    split = rng.integers(0, a.dc_folds, size=len(u))[inv].astype(np.int8)
    rows = np.concatenate([src_rows, tgt_rows])
    d = np.concatenate([np.zeros(len(src_rows), np.int8), np.ones(len(tgt_rows), np.int8)])
    p = np.full(len(rows), np.nan)
    params = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255, num_threads=a.workers,
                  verbose=-1, seed=a.seed)
    sp = split[rows]
    imp = np.zeros(len(cols))
    for k in range(a.dc_folds):
        tr_s = np.flatnonzero((sp != k) & (d == 0))
        tr_t = np.flatnonzero((sp != k) & (d == 1))
        m = min(len(tr_s), len(tr_t), a.dc_max_rows // 2)
        tr = np.sort(np.concatenate([rng.choice(tr_s, m, replace=False), rng.choice(tr_t, m, replace=False)]))
        b = lgb.train(params, lgb.Dataset(X.iloc[rows[tr]][cols], label=d[tr]), num_boost_round=a.dc_rounds)
        te = np.flatnonzero(sp == k)
        p[te] = predict_raw([b], X.iloc[rows[te]], cols, num_threads=a.workers)
        imp += b.feature_importance("gain")
    auc = float(roc_auc_score(d, p))
    p_src = p[: len(src_rows)]
    floor = float((p_src <= a.dc_pclip).mean())
    ceil = float((p_src >= 1 - a.dc_pclip).mean())
    ps = np.clip(p_src, a.dc_pclip, 1 - a.dc_pclip)
    w = ps / (1 - ps)
    w /= w.mean()
    n_trunc = int((w > a.dc_wmax).sum())
    w = np.minimum(w, a.dc_wmax)
    w /= w.mean()
    ess = float(w.sum() ** 2 / (w ** 2).sum() / len(w))
    q = np.quantile(w, [0.01, 0.1, 0.5, 0.9, 0.99])
    top = sorted(zip(cols, imp / max(imp.sum(), 1e-12)), key=lambda kv: -kv[1])[:10]
    diag = {"domain_auc_oof": auc, "ess_frac": ess, "n_dc_features": len(cols), "src_frac_at_p_floor": floor,
            "src_frac_at_p_ceil": ceil, "p_src_quantiles_50_90_99_999": np.quantile(p_src, [0.5, 0.9, 0.99, 0.999]).tolist(), "w_quantiles_1_10_50_90_99": q.tolist(), "n_truncated": n_trunc,
            "p_src_mean": float(p[: len(src_rows)].mean()), "p_tgt_mean": float(p[len(src_rows):].mean()),
            "dc_top_features": [(c, round(float(v), 4)) for c, v in top], "secs": round(time.time() - t, 1)}
    log(f"   domain classifier ({len(cols)} features): OOF AUC {auc:.4f}, source rows at p floor {floor:.4f} / ceil "
        f"{ceil:.4f}, ESS {ess:.4f} of {len(w):,} source rows, weight quantiles "
        f"{np.round(q, 4).tolist()}, {n_trunc:,} truncated at {a.dc_wmax}; top {top[:5]} ({time.time() - t:.0f}s)")
    return w.astype(np.float32), diag


# ----------------------------------------------------------------------------------------------
# Matcher fit (train_matcher._fit + optional validation weights, seed override, monotone constraints)
# ----------------------------------------------------------------------------------------------
def fit_lgb(X: pd.DataFrame, y: np.ndarray, tr, w_tr, va, w_va, a, cat_cols, mono=None, seed=None):
    import lightgbm as lgb

    Xtr = X.iloc[tr]
    for c in cat_cols:
        Xtr = Xtr.assign(**{c: Xtr[c].cat.remove_unused_categories()})
    dtr = lgb.Dataset(Xtr, label=y[tr], weight=w_tr, categorical_feature=cat_cols or "auto", free_raw_data=True)
    dva = lgb.Dataset(X.iloc[va], label=y[va], weight=w_va, reference=dtr, categorical_feature=cat_cols or "auto")
    params = _params(a)
    if seed is not None:
        params["seed"] = seed
    if mono is not None:
        params["monotone_constraints"] = mono
        params["monotone_constraints_method"] = a.mono_method
    t = time.time()
    cbs = [lgb.early_stopping(a.early_stop, verbose=False)]
    if a.log_period > 0:
        cbs.append(lgb.log_evaluation(a.log_period))
    b = lgb.train(params, dtr, num_boost_round=a.rounds, valid_sets=[dva], valid_names=["val"], callbacks=cbs)
    log(f"   trained on {len(tr):,} rows: best_iter={b.best_iteration}, "
        f"val logloss={b.best_score['val']['binary_logloss']:.5f} ({time.time() - t:.0f}s)")
    return b


# ----------------------------------------------------------------------------------------------
# Scoring helpers
# ----------------------------------------------------------------------------------------------
def summarise(ctx: EvalContext, cal: np.ndarray) -> tuple[dict, pd.DataFrame]:
    score, sel, pred, sc, _ = ctx.decode(cal)
    n = len(ctx.truth)
    n_true = sum(len(v) for v in ctx.truth.values())
    tp = int((sel & (ctx.y == 1)).sum())
    npred = int(sel.sum())
    d = {"macro_f05": score, "pred_empty_rate": 1.0 - sum(1 for v in pred.values() if v) / n,
         "true_empty_rate": sum(1 for v in ctx.truth.values() if not v) / n,
         "pred_pairs_per_s1": npred / n, "true_pairs_per_s1": n_true / n,
         "pair_precision": tp / max(npred, 1), "pair_recall": tp / max(n_true, 1)}
    return d, sc


def shift_scores(ctx: EvalContext, cal: np.ndarray) -> dict:
    c = np.clip(cal.astype(np.float64), 1e-7, 1 - 1e-7)
    lg = np.log(c / (1 - c))
    return {f"{s:+.2f}": ctx.decode(1 / (1 + np.exp(-(lg + s))))[0] for s in SHIFTS}


# ----------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------
def load_feats(path: str) -> pd.DataFrame:
    """Feature cache written by src/self_train.py save_feats (same reader, inlined so the lane code snapshot
    needs only this module + train_matcher / features / decode / metric)."""
    import pyarrow.feather as feather

    from src.features import _arrow_series

    meta = json.load(open(path + ".json"))
    t = feather.read_table(path, memory_map=False)
    cols = meta["columns"]
    num = [c for c in cols if c not in ("s1_id", "cand_id", "s1_row", "pool_row", "country")]
    M = np.empty((t.num_rows, len(num)), dtype=np.float32)
    for j, c in enumerate(num):
        M[:, j] = t.column(c).to_numpy()
    df = pd.DataFrame(M, columns=num, copy=False)
    df["country"] = pd.Categorical.from_codes(t.column("country").to_numpy(), categories=meta["country_categories"])
    df.insert(0, "pool_row", t.column("pool_row").to_numpy().astype(np.int32))
    df.insert(0, "s1_row", t.column("s1_row").to_numpy().astype(np.int32))
    df.insert(0, "cand_id", _arrow_series(t.column("cand_id"), "cand_id"))
    df.insert(0, "s1_id", _arrow_series(t.column("s1_id"), "s1_id"))
    assert list(df.columns) == cols, "feature cache column order mismatch"
    log(f"feature cache loaded: {path} ({len(df):,} rows)")
    return df


def _load(a):
    import pyarrow.parquet as pq

    info = json.load(open(os.path.join(a.prep_dir, "prep.json")))
    feats = load_feats(a.feats_cache)
    if len(feats) != info["n_rows"] or _cache_checksum(feats["s1_row"].to_numpy(), feats["pool_row"].to_numpy()) \
            != info["checksum"]:
        raise SystemExit("feature cache does not match the prep row order")
    rm = pq.read_table(os.path.join(a.prep_dir, "rowmeta.parquet"))
    y = rm.column("y").to_numpy().astype(np.int8)
    fold_row = rm.column("fold").to_numpy().astype(np.int16)
    ck_row = np.asarray(rm.column("ck").cast(pa.string()).to_numpy(zero_copy_only=False))
    tr = pl.read_parquet(os.path.join(a.prep_dir, "truth.parquet"))
    truth = {s: set(m or ()) for s, m in zip(tr.get_column("s1_id").to_list(), tr.get_column("matched").to_list())}
    groups = dict(zip(tr.get_column("s1_id").to_list(), tr.get_column("ck").to_list()))
    log(f"loaded: {len(feats):,} rows, {int(y.sum()):,} positive, {len(truth):,} S1 {info['by_country_s1']}")
    return feats, y, fold_row, ck_row, truth, groups, info


def run(a) -> None:
    import pyarrow.parquet as pq
    from sklearn.isotonic import IsotonicRegression

    t_all = time.time()
    arm = ARMS[a.arm]
    os.makedirs(a.out_dir, exist_ok=True)
    res_path = os.path.join(a.out_dir, "results.jsonl")
    feats, y, fold_row, ck_row, truth, groups, info = _load(a)
    feat_cols = [f for f in feature_columns(feats) if f not in set(filter(None, a.drop_features.split(",")))]
    cat_cols = [c for c in feat_cols if isinstance(feats[c].dtype, pd.CategoricalDtype)]
    X = feats[feat_cols]
    const = [c for c in feat_cols if c not in cat_cols and np.nanmin(X[c].to_numpy()) == np.nanmax(X[c].to_numpy())]
    log(f"arm {a.arm} {arm}: {len(feat_cols)} features (constant in this table: {const})")
    if arm.get("recode"):
        X = recode_missing(X, MONO_POS + MONO_NEG)
    if arm.get("rank"):
        X = rank_transform(X, ck_row, arm.get("rank_group"))
    mono = mono_vector(feat_cols) if arm.get("mono") else None
    if mono is not None:
        log(f"   monotone: +1 on {[c for c, m in zip(feat_cols, mono) if m > 0]}; "
            f"-1 on {[c for c, m in zip(feat_cols, mono) if m < 0]} (method {a.mono_method})")
    lgb_seed = arm.get("lgb_seed")
    s1r = feats["s1_row"].to_numpy()
    n = len(feats)
    u_rows, inv = np.unique(s1r, return_inverse=True)
    inner = (np.random.default_rng(a.seed + 1).random(len(u_rows)) < a.inner_val_frac)[inv]

    def iso_fit(raw, rows, w=None):
        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw[rows], y[rows], sample_weight=w)

    def write(line: dict) -> None:
        line.update(arm=a.arm, arm_spec=arm, freq_rate=os.environ.get("AMLC_FREQ_RATE", "0"),
                    config={k: getattr(a, k) for k in ("feats_cache", "prep_dir", "workers", "seed", "lr", "leaves",
                                                       "min_data_in_leaf", "feature_fraction", "rounds", "early_stop",
                                                       "inner_val_frac", "drop_features", "mono_method", "dc_folds",
                                                       "dc_rounds", "dc_max_rows", "dc_pclip", "dc_wmax")},
                    data=info["config"])
        with open(res_path, "a") as fh:
            fh.write(json.dumps(line, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")

    def save_scores(tag: str, ctx: EvalContext, raw: np.ndarray, cal: np.ndarray, sc: pd.DataFrame) -> None:
        sc.reset_index().to_parquet(os.path.join(a.out_dir, f"entity_{tag}.parquet"), index=False)
        take = pa.array(ctx.rows, pa.int64())
        pq.write_table(pa.table({"s1_id": _as_arrow(feats["s1_id"]).take(take),
                                 "cand_id": _as_arrow(feats["cand_id"]).take(take), "label": pa.array(ctx.y),
                                 "raw": pa.array(raw.astype(np.float32)), "cal": pa.array(cal.astype(np.float32))}),
                       os.path.join(a.out_dir, f"preds_{tag}.parquet"), compression="zstd")

    if a.mode == "kfold":
        if arm.get("weight"):
            raise SystemExit("kfold mode: importance weighting needs a target country (arms B / C are LOCO-only)")
        t = time.time()
        rows_all = np.flatnonzero(fold_row >= 0)
        oof = np.full(n, np.nan)
        its = []
        for k in range(a.folds):
            te = np.flatnonzero(fold_row == k)
            tr_all = np.flatnonzero((fold_row >= 0) & (fold_row != k))
            va, tr = tr_all[inner[tr_all]], tr_all[~inner[tr_all]]
            log(f"[{a.arm} kfold] fold {k + 1}/{a.folds}: fit {len(tr):,}, early-stop {len(va):,}, predict {len(te):,}")
            b = fit_lgb(X, y, tr, np.ones(len(tr), np.float32), va, None, a, cat_cols, mono, lgb_seed)
            its.append(b.best_iteration)
            oof[te] = predict_raw([b], X.iloc[te], feat_cols, num_threads=a.workers)
        iso = iso_fit(oof, rows_all)
        cal = iso.predict(oof[rows_all])
        ctx = EvalContext(feats, rows_all, y, truth, groups, a)
        r = evaluate(f"{a.arm}/kfold_oof", f"{a.folds}-fold in-country CV (shared folds), arm {a.arm}", ctx, cal,
                     oof[rows_all], sweep=False)
        d, sc = summarise(ctx, cal)
        per_c = {c: float(sc.loc[[s for s in sc.index if groups.get(s) == c], "f05"].mean())
                 for c in sorted(set(groups.values()))}
        save_scores("kfold", ctx, oof[rows_all], cal, sc)
        write({"mode": "kfold", "holdout": None, **d, "per_country_f05": per_c, "auc_cal": r["pair_cal"].get("auc"),
               "expected_f05": r["expected_f05_mean_all"], "best_iters": its, "secs": round(time.time() - t, 1)})
        log(f"RESULT {a.arm} kfold: macro F0.5 {d['macro_f05']:.5f} per country {per_c} | pred-empty "
            f"{d['pred_empty_rate']:.4f} vs {d['true_empty_rate']:.4f} | pairs/S1 {d['pred_pairs_per_s1']:.3f} vs "
            f"{d['true_pairs_per_s1']:.3f}")
        log(f"done in {time.time() - t_all:.0f}s")
        return

    for hname in [h.strip() for h in a.holdouts.split(",") if h.strip()]:
        t = time.time()
        holdout = country_key(hname)
        is_src = (ck_row != holdout) & (ck_row != "")
        src_rows = np.flatnonzero(is_src & (fold_row >= 0))
        ev = np.flatnonzero(ck_row == holdout)
        if len(ev) == 0 or len(src_rows) == 0:
            raise SystemExit(f"holdout {hname}: no target or no source rows")
        ev_truth = {k: s for k, s in truth.items() if groups.get(k) == holdout}
        tr_truth = {k: s for k, s in truth.items() if groups.get(k) != holdout}
        ctx_ev = EvalContext(feats, ev, y, ev_truth, groups, a)
        ctx_src = EvalContext(feats, src_rows, y, tr_truth, groups, a)
        log(f"==== {a.arm} holdout {hname} ({holdout}): target {len(ev_truth):,} S1 / {len(ev):,} rows, source "
            f"{len(tr_truth):,} S1 / {len(src_rows):,} rows")
        wrow = np.ones(n, dtype=np.float32)
        wdiag = None
        if arm.get("weight"):
            w_src, wdiag = domain_weights(X, src_rows, ev, s1r, a,
                                          DC_SEMANTIC if arm.get("dc_cols") == "semantic" else None)
            wrow[src_rows] = w_src
        oof = np.full(n, np.nan)
        raw_t = np.zeros(len(ev))
        its = []
        for k in range(a.folds):
            te = np.flatnonzero(is_src & (fold_row == k))
            tr_all = np.flatnonzero(is_src & (fold_row >= 0) & (fold_row != k))
            va, tr = tr_all[inner[tr_all]], tr_all[~inner[tr_all]]
            log(f"[{a.arm} {hname}] fold {k + 1}/{a.folds}: fit {len(tr):,} rows, early-stop {len(va):,}, "
                f"predict {len(te):,} + target {len(ev):,}")
            b = fit_lgb(X, y, tr, wrow[tr], va, wrow[va] if arm.get("weight") else None, a, cat_cols, mono, lgb_seed)
            its.append(b.best_iteration)
            oof[te] = predict_raw([b], X.iloc[te], feat_cols, num_threads=a.workers)
            raw_t += predict_raw([b], X.iloc[ev], feat_cols, num_threads=a.workers) / a.folds
        iso = iso_fit(oof, src_rows, wrow[src_rows] if arm.get("weight") else None)
        cal_t = iso.predict(raw_t)
        r = evaluate(f"{a.arm}/loco:{holdout}", f"arm {a.arm}: train {sorted(set(ck_row) - {holdout, ''})} only "
                     f"({a.folds} fold models averaged, isotonic on source OOF), score all {len(ev_truth):,} S1 of "
                     f"{holdout}", ctx_ev, cal_t, raw_t, sweep=False)
        d, sc = summarise(ctx_ev, cal_t)
        iso_o = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_t, ctx_ev.y)
        oracle = ctx_ev.decode(iso_o.predict(raw_t))[0]
        shifts = shift_scores(ctx_ev, cal_t)
        src_f = ctx_src.decode(iso.predict(oof[src_rows]))[0]
        extra = {}
        if arm.get("weight"):
            iso_u = iso_fit(oof, src_rows)
            extra["macro_f05_unweighted_iso"] = ctx_ev.decode(iso_u.predict(raw_t))[0]
        save_scores(f"loco_{hname}", ctx_ev, raw_t, cal_t, sc)
        secs = time.time() - t
        write({"mode": "loco", "holdout": hname, **d, "target_auc_cal": r["pair_cal"].get("auc"),
               "target_auc_raw": r.get("pair_raw", {}).get("auc"), "target_logloss_cal": r["pair_cal"].get("logloss"),
               "expected_f05": r["expected_f05_mean_all"], "oracle_calibration_f05": oracle, "shift_f05": shifts,
               "source_oof_f05": src_f, "best_iters": its, "weights": wdiag, **extra, "secs": round(secs, 1),
               "n_target_rows": int(len(ev)), "n_source_rows": int(len(src_rows))})
        log(f"RESULT {a.arm} {hname}: target macro F0.5 {d['macro_f05']:.5f} | expected {r['expected_f05_mean_all']:.5f}"
            f" | oracle-cal {oracle:.5f} | shifts {shifts} | source OOF {src_f:.5f} | pred-empty "
            f"{d['pred_empty_rate']:.4f} vs {d['true_empty_rate']:.4f} | pairs/S1 {d['pred_pairs_per_s1']:.3f} vs "
            f"{d['true_pairs_per_s1']:.3f} | P {d['pair_precision']:.4f} R {d['pair_recall']:.4f} | {extra} | {secs:.0f}s")
    log(f"done in {time.time() - t_all:.0f}s")


# ----------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------
def report(a) -> None:
    lines = []
    for arm in sorted(os.listdir(a.runs_dir)):
        p = os.path.join(a.runs_dir, arm, "results.jsonl")
        if os.path.exists(p):
            lines += [json.loads(x) for x in open(p) if x.strip()]
    if not lines:
        raise SystemExit(f"no results under {a.runs_dir}")
    rng = np.random.default_rng(0)

    def ent(arm, tag):
        p = os.path.join(a.runs_dir, arm, f"entity_{tag}.parquet")
        if not os.path.exists(p):
            return None
        d = pd.read_parquet(p)
        return d.set_index(d.columns[0])["f05"]  # metric.entity_scores index = source1_entity_id

    rows = []
    for L in lines:
        tag = "kfold" if L["mode"] == "kfold" else f"loco_{L['holdout']}"
        e, b = ent(L["arm"], tag), ent(a.base, tag)
        delta = ci_lo = ci_hi = float("nan")
        if e is not None and b is not None and L["arm"] != a.base:
            dd = (e - b.reindex(e.index)).to_numpy()
            delta = float(dd.mean())
            bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(a.boot)])
            ci_lo, ci_hi = np.quantile(bs, [0.025, 0.975]).tolist()
        w = L.get("weights") or {}
        rows.append({"arm": L["arm"], "mode": L["mode"], "holdout": L.get("holdout"), "macro_f05": L["macro_f05"],
                     f"d_vs_{a.base}": delta, "ci95_lo": ci_lo, "ci95_hi": ci_hi,
                     "empty_pred": L["pred_empty_rate"], "empty_true": L["true_empty_rate"],
                     "pairs_s1_pred": L["pred_pairs_per_s1"], "pairs_s1_true": L["true_pairs_per_s1"],
                     "pair_P": L["pair_precision"], "pair_R": L["pair_recall"], "auc": L.get("target_auc_cal"),
                     "oracle_cal": L.get("oracle_calibration_f05"), "src_oof": L.get("source_oof_f05"),
                     "dc_auc": w.get("domain_auc_oof"), "ess": w.get("ess_frac"), "secs": L.get("secs")})
    df = pd.DataFrame(rows).sort_values(["mode", "holdout", "arm"])
    with pd.option_context("display.max_rows", 200, "display.max_columns", None, "display.width", 250,
                           "display.float_format", "{:.5f}".format):
        print(df.to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)
        print(f"written {a.out}")


# ----------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("prep", "run", "report"):
        raise SystemExit("usage: python -m src.dg_methods {prep,run,report} ...")
    cmd, rest = argv[0], argv[1:]
    if cmd == "report":
        ap = argparse.ArgumentParser()
        ap.add_argument("--runs-dir", required=True)
        ap.add_argument("--base", default="V0")
        ap.add_argument("--boot", type=int, default=1000)
        ap.add_argument("--out", default=None)
        report(ap.parse_args(rest))
        return 0
    ap = build_parser()
    for act in ap._actions:  # run mode reads everything from --prep-dir / --feats-cache
        if cmd == "run" and act.dest in ("cands", "norm_dir", "pairs", "gt"):
            act.required = False
    ap.add_argument("--feats-cache", required=True, help="feather feature cache (src/self_train.py save_feats)")
    ap.add_argument("--prep-dir", default=None, help="run: output dir of 'prep'")
    ap.add_argument("--arm", choices=sorted(ARMS), default="V0")
    ap.add_argument("--mode", choices=["loco", "kfold"], default="loco")
    ap.add_argument("--holdouts", default="India,US")
    ap.add_argument("--mono-method", default="intermediate", choices=["basic", "intermediate", "advanced"])
    ap.add_argument("--dc-folds", type=int, default=3, help="domain classifier cross-fit splits (S1-grouped)")
    ap.add_argument("--dc-rounds", type=int, default=300)
    ap.add_argument("--dc-max-rows", type=int, default=3_000_000, help="class-balanced training rows per split")
    ap.add_argument("--dc-pclip", type=float, default=0.01)
    ap.add_argument("--dc-wmax", type=float, default=20.0)
    a = ap.parse_args(rest)
    if cmd == "prep":
        prep(a)
    else:
        if not a.prep_dir:
            raise SystemExit("run needs --prep-dir")
        run(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
