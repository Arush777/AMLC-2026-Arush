"""Train the pair matcher: features -> LightGBM -> isotonic calibration -> expected-F0.5 decode.

    python -m src.train_matcher --cands cands_train.parquet --norm-dir ROOT/norm \
        --pairs ROOT/parquet/pairs.parquet --gt ROOT/parquet/gt.parquet --out-dir ROOT/models/m1 \
        [--max-s1 300000] [--holdout-country India] [--folds 5] [--neg-ratio 0] [--workers 16]

Modes
  k-fold (default)    S1 ids are split into --folds random groups (GroupKFold by s1_id). Each fold
                      model is trained on the other folds (early stopping on a --inner-val-frac
                      slice of the training S1 ids, never on the scored fold) and predicts its fold
                      -> out-of-fold probabilities for every row. Isotonic calibration is fit on the
                      OOF probabilities. Saved model = the fold models (predict.py averages them),
                      or one refit on everything with --refit.
  --holdout-country X train on the other countries (early stopping + calibration on a held-out
                      slice of THEIR S1 ids) and score country X, which the model sees as an unseen
                      category exactly like France at test time. Also reports the score with an
                      oracle calibrator fit on X to separate ranking from calibration transfer.

Evaluation (always on S1 ids, never pairs): decode (src.decode, expected F0.5) -> one-parent rule
(a vendor id claimed by several S1 ids keeps only its highest-probability claim) ->
src.metric.macro_f05 over ALL evaluated S1 ids of the ground truth (no candidates = empty
prediction; singletons included). Printed: breakdown per country and true-match-count bucket,
pair-level precision/recall per source, AUC/log-loss, a plain threshold sweep 0.30..0.90.

Evaluated S1 set (--eval-universe): 'all' = every S1 id of the normalised S1 table in the
candidate countries that is in gt; 'cands' = only S1 ids present in the candidate table (use when
blocking ran with --max-s1); 'auto' picks 'all' when the candidates cover >= 50% of it.
--max-s1 N samples N ids from that set AFTER the competition features are computed on the whole
candidate table (so they match full-scale test conditions).

Outputs in --out-dir: model_fold{k}.txt / model_holdout.txt / model_full.txt, calibrator.pkl,
features.json (feature list + model list + decode settings), metrics.json, importance.csv,
oof.parquet (s1_id, cand_id, label, raw, cal, fold).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

if __package__ in (None, ""):  # allow `python src/train_matcher.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.decode import decode_arrays  # noqa: E402
from src.features import (BLOCK_FLAGS, BLOCK_RANKS, BLOCK_SIMS, build_features, build_idf_tables,  # noqa: E402
                          feature_columns, load_norm, log)
from src.metric import breakdown, entity_scores  # noqa: E402
from src.normalize import country_key  # noqa: E402

CAND_COLUMNS = ["s1_id", "cand_id", "country", "src"] + BLOCK_SIMS + ["from_reverse"] + BLOCK_FLAGS + BLOCK_RANKS
THRESHOLDS = [round(x, 2) for x in np.arange(0.30, 0.901, 0.05)]


# ----------------------------------------------------------------------------------------------
# Shared helpers (also used by src/predict.py)
# ----------------------------------------------------------------------------------------------
def read_cands(path: str) -> pl.DataFrame:
    import pyarrow.parquet as pq

    names = set(pq.ParquetFile(path).schema_arrow.names)
    missing = {"s1_id", "cand_id"} - names
    if missing:
        raise ValueError(f"{path}: candidate parquet lacks {sorted(missing)}")
    return pl.read_parquet(path, columns=[c for c in CAND_COLUMNS if c in names])


def load_tables(norm_dir: str, s1_table: str, pool_tables: str):
    s1 = load_norm(os.path.join(norm_dir, f"{s1_table}.parquet"))
    pool = load_norm([os.path.join(norm_dir, f"{t.strip()}.parquet") for t in pool_tables.split(",") if t.strip()])
    return s1, pool


def one_parent(selected: np.ndarray, pool_rows: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Keep, for every pool record selected by several S1 records, only the highest-probability
    claim (ties: first row). Returns a new mask."""
    idx = np.flatnonzero(selected)
    out = np.zeros(len(selected), dtype=bool)
    if len(idx) == 0:
        return out
    order = np.lexsort((-probs[idx], pool_rows[idx]))
    sidx = idx[order]
    pr = pool_rows[sidx]
    first = np.ones(len(sidx), dtype=bool)
    first[1:] = pr[1:] != pr[:-1]
    out[sidx[first]] = True
    return out


def _as_arrow(series: pd.Series):
    return pa.array(series) if not isinstance(series, (pa.Array, pa.ChunkedArray)) else series


def selected_pred(mask: np.ndarray, probs: np.ndarray, s1_rows: np.ndarray, s1_ids, cand_ids) -> dict:
    """{s1_id: [cand ids, prob desc]} for the rows in ``mask`` (row-aligned arrays)."""
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return {}
    rows = rows[np.lexsort((-probs[rows], s1_rows[rows]))]
    take = pa.array(rows, pa.int64())
    s1s = _as_arrow(s1_ids).take(take).to_pylist()
    cs = _as_arrow(cand_ids).take(take).to_pylist()
    out: dict = {}
    for s, c in zip(s1s, cs):
        lst = out.get(s)
        if lst is None:
            out[s] = [c]
        else:
            lst.append(c)
    return out


def predict_raw(boosters, feats: pd.DataFrame, feat_cols: list, chunk_rows: int = 2_000_000,
                num_threads: int = 0) -> np.ndarray:
    """Average predicted probability of the boosters, in row chunks (bounded conversion memory)."""
    n = len(feats)
    out = np.zeros(n, dtype=np.float64)
    for lo in range(0, n, chunk_rows):
        X = feats.iloc[lo:lo + chunk_rows][feat_cols]
        acc = np.zeros(len(X))
        for b in boosters:
            acc += b.predict(X, num_threads=num_threads)
        out[lo:lo + len(X)] = acc / len(boosters)
    return out


def add_missing_features(feats: pd.DataFrame, feat_cols: list) -> list:
    missing = [f for f in feat_cols if f not in feats.columns]
    for f in missing:
        feats[f] = np.float32(np.nan)
    return missing


def read_gt(path: str) -> pl.DataFrame:
    """gt parquet (source1_entity_id, matched_entity_ids as comma string or list) -> s1_id, matched(list)."""
    g = pl.read_parquet(path)
    g = g.rename({g.columns[0]: "s1_id", g.columns[1]: "matched"}).select("s1_id", "matched")
    if g.schema["matched"] == pl.Utf8:
        g = g.with_columns(pl.col("matched").fill_null("").str.split(","))
    return g.with_columns(pl.col("s1_id").str.strip_chars(),
                          pl.col("matched").list.eval(pl.element().str.strip_chars())
                          .list.eval(pl.element().filter(pl.element().str.len_chars() > 0)))


# ----------------------------------------------------------------------------------------------
# Training helpers
# ----------------------------------------------------------------------------------------------
def _params(a) -> dict:
    return dict(objective="binary", learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_data_in_leaf,
                feature_fraction=a.feature_fraction, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                max_bin=255, num_threads=a.workers, verbose=-1, seed=a.seed, metric="binary_logloss",
                max_cat_to_onehot=8, cat_smooth=10.0)


def _sample_negatives(rows: np.ndarray, y: np.ndarray, s1_rank: np.ndarray, neg_ratio: float, hard_rank: int,
                      rng) -> tuple[np.ndarray, np.ndarray]:
    """All positives + negatives ranked <= hard_rank within their S1 (by base score) + a Bernoulli
    sample of the rest weighted 1/q, so about neg_ratio negatives per positive are kept."""
    w = np.ones(len(rows), dtype=np.float32)
    if neg_ratio <= 0:
        return rows, w
    yy = y[rows]
    hard = (yy == 0) & (s1_rank[rows] <= hard_rank)
    easy = (yy == 0) & ~hard
    n_pos, n_hard, n_easy = int((yy == 1).sum()), int(hard.sum()), int(easy.sum())
    budget = neg_ratio * n_pos - n_hard
    q = 1.0 if n_easy == 0 else float(np.clip(budget / n_easy, 0.01, 1.0))
    keep = ~easy | (rng.random(len(rows)) < q)
    w[easy] = 1.0 / q
    log(f"   negatives: {n_pos:,} pos, {n_hard:,} hard neg kept, easy neg sampled at q={q:.3f} "
        f"-> {int(keep.sum()):,} training rows")
    return rows[keep], w[keep]


def _fit(X: pd.DataFrame, y: np.ndarray, tr_rows, w_tr, va_rows, a, cat_cols, restrict_cats: bool):
    import lightgbm as lgb

    Xtr = X.iloc[tr_rows]
    Xva = X.iloc[va_rows]
    if restrict_cats:  # categories unseen in training -> NaN at predict time (France-like)
        for c in cat_cols:
            Xtr = Xtr.assign(**{c: Xtr[c].cat.remove_unused_categories()})
    dtr = lgb.Dataset(Xtr, label=y[tr_rows], weight=w_tr, categorical_feature=cat_cols or "auto",
                      free_raw_data=True)
    dva = lgb.Dataset(Xva, label=y[va_rows], reference=dtr, categorical_feature=cat_cols or "auto")
    t = time.time()
    b = lgb.train(_params(a), dtr, num_boost_round=a.rounds, valid_sets=[dva], valid_names=["val"],
                  callbacks=[lgb.early_stopping(a.early_stop, verbose=False), lgb.log_evaluation(a.log_period)])
    log(f"   trained on {len(tr_rows):,} rows: best_iter={b.best_iteration}, "
        f"val logloss={b.best_score['val']['binary_logloss']:.5f} ({time.time() - t:.0f}s)")
    return b


def _pair_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score

    out = {"n": int(len(y)), "pos": int(y.sum())}
    if 0 < y.sum() < len(y):
        pc_ = np.clip(p, 1e-6, 1 - 1e-6)
        out.update(auc=float(roc_auc_score(y, p)), logloss=float(log_loss(y, pc_)))
    return out


class EvalContext:
    """Row-aligned arrays + truth for one evaluation slice."""

    def __init__(self, feats: pd.DataFrame, rows: np.ndarray, y: np.ndarray, truth: dict, groups: dict, a):
        self.rows = rows
        self.s1_rows = feats["s1_row"].to_numpy()[rows]
        self.pool_rows = feats["pool_row"].to_numpy()[rows]
        take = pa.array(rows, pa.int64())
        self.s1_ids = _as_arrow(feats["s1_id"]).take(take)
        self.cand_ids = _as_arrow(feats["cand_id"]).take(take)
        self.y = y[rows]
        self.truth = truth
        self.groups = groups
        self.a = a
        if "is_s2" in feats.columns:
            self.is_s2 = feats["is_s2"].to_numpy()[rows] > 0.5
        else:
            self.is_s2 = np.asarray([x.startswith("S2-") for x in self.cand_ids.to_pylist()], dtype=bool)

    def score_mask(self, sel: np.ndarray, probs: np.ndarray, apply_one_parent: bool = True):
        if apply_one_parent:
            sel = one_parent(sel, self.pool_rows, probs)
        pred = selected_pred(sel, probs, self.s1_rows, self.s1_ids, self.cand_ids)
        pred_sets = {k: set(v) for k, v in pred.items()}
        sc = entity_scores(pred_sets, self.truth)
        return float(sc["f05"].mean()) if len(sc) else float("nan"), sel, pred_sets, sc

    def decode(self, probs: np.ndarray, apply_one_parent: bool = True):
        a = self.a
        r = decode_arrays(self.s1_rows, probs, method="expected_f", min_prob=a.min_prob, max_k=a.max_k,
                          n_jobs=a.workers)
        return self.score_mask(r.selected, probs, apply_one_parent)


def _source_metrics(ctx: EvalContext, sel: np.ndarray) -> dict:
    out = {}
    for src, is_src in (("S2", ctx.is_s2), ("S3", ~ctx.is_s2)):
        n_true = sum(1 for v in ctx.truth.values() for x in v if x.startswith(src + "-"))
        tp = int((sel & is_src & (ctx.y == 1)).sum())
        n_pred = int((sel & is_src).sum())
        p = tp / n_pred if n_pred else float("nan")
        r = tp / n_true if n_true else float("nan")
        f = 1.25 * p * r / (0.25 * p + r) if (n_pred and n_true and tp) else 0.0
        out[src] = {"pairs_true": n_true, "pairs_pred": n_pred, "tp": tp, "precision": p, "recall": r, "f05": f,
                    "blocking_recall": float((is_src & (ctx.y == 1)).sum() / n_true) if n_true else float("nan")}
    return out


def evaluate(tag: str, ctx: EvalContext, cal: np.ndarray, raw: np.ndarray | None = None, sweep: bool = True) -> dict:
    """Decode + one-parent + macro F0.5 over the whole evaluated S1 set, with diagnostics."""
    t = time.time()
    res: dict = {"n_s1": len(ctx.truth), "n_rows": int(len(ctx.rows))}
    n_true_pairs = sum(len(v) for v in ctx.truth.values())
    res["blocking_pair_recall"] = float(ctx.y.sum() / n_true_pairs) if n_true_pairs else float("nan")
    res["pair_cal"] = _pair_metrics(ctx.y, cal)
    if raw is not None:
        res["pair_raw"] = _pair_metrics(ctx.y, raw)
    score, sel, pred, sc = ctx.decode(cal, apply_one_parent=True)
    res["macro_f05"] = score
    res["macro_f05_no_one_parent"] = ctx.decode(cal, apply_one_parent=False)[0]
    if raw is not None:
        res["macro_f05_raw_probs"] = ctx.decode(raw, apply_one_parent=True)[0]
    res["per_source"] = _source_metrics(ctx, sel)
    bd = breakdown(pred, ctx.truth, ctx.groups, scores=sc)
    res["breakdown"] = [{"dimension": d, "slice": s, **{k: (None if isinstance(v, float) and np.isnan(v) else v)
                                                        for k, v in row.items()}}
                        for (d, s), row in bd.to_dict(orient="index").items()]
    if sweep:
        res["threshold_sweep"] = {str(th): ctx.score_mask(cal > th, cal)[0] for th in THRESHOLDS}
    print(f"\n==== {tag}: macro F0.5 = {score:.5f}  (S1 ids {len(ctx.truth):,}, rows {len(ctx.rows):,}, "
          f"blocking pair recall {res['blocking_pair_recall']:.4f}, {time.time() - t:.0f}s)")
    pr_ = res["pair_cal"]
    print(f"  pair-level (calibrated): AUC {pr_.get('auc', float('nan')):.5f}  logloss {pr_.get('logloss', float('nan')):.5f}"
          + (f"   raw: AUC {res['pair_raw'].get('auc', float('nan')):.5f} logloss "
             f"{res['pair_raw'].get('logloss', float('nan')):.5f}" if raw is not None else ""))
    print(f"  expected-F decode: with one-parent {score:.5f} | without {res['macro_f05_no_one_parent']:.5f}"
          + (f" | on raw probs {res['macro_f05_raw_probs']:.5f}" if raw is not None else ""))
    if sweep:
        best = max(res["threshold_sweep"].items(), key=lambda kv: kv[1])
        print("  threshold sweep (p > t, one-parent): "
              + "  ".join(f"{k}:{v:.4f}" for k, v in res["threshold_sweep"].items())
              + f"   best {best[0]} -> {best[1]:.5f}")
    for s, m in res["per_source"].items():
        print(f"  source {s}: pair P {m['precision']:.4f} R {m['recall']:.4f} F0.5 {m['f05']:.4f} "
              f"(true {m['pairs_true']:,}, pred {m['pairs_pred']:,}, blocking recall {m['blocking_recall']:.4f})")
    with pd.option_context("display.max_rows", 200, "display.max_columns", None, "display.width", 250,
                           "display.float_format", "{:.4f}".format):
        print(bd)
    return res


# ----------------------------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------------------------
def run(a) -> dict:
    t_all = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    timings = {}

    t = time.time()
    cands = read_cands(a.cands)
    s1_tab, pool_tab = load_tables(a.norm_dir, a.s1_table, a.pool_tables)
    gt = read_gt(a.gt)
    log(f"loaded: cands {cands.height:,} rows, S1 {s1_tab.num_rows:,}, pool {pool_tab.num_rows:,}, gt {gt.height:,}")
    idf = build_idf_tables(s1_tab)
    timings["load"] = time.time() - t

    # ---- evaluated S1 universe
    s1_meta = pl.from_arrow(s1_tab.select(["entity_id", "country"])).rename({"entity_id": "s1_id"})
    ck_map = {c: country_key(c) for c in s1_meta.get_column("country").fill_null("").unique().to_list()}
    s1_meta = s1_meta.with_columns(pl.col("country").fill_null("").replace_strict(ck_map, return_dtype=pl.Utf8)
                                   .alias("ck")).unique("s1_id", keep="first")
    cand_s1 = cands.select("s1_id").unique()
    cand_meta = cand_s1.join(s1_meta, on="s1_id", how="inner")
    cand_cks = set(cand_meta.get_column("ck").unique().to_list())
    univ_all = s1_meta.filter(pl.col("ck").is_in(list(cand_cks))).join(gt.select("s1_id"), on="s1_id", how="semi")
    cov = cand_meta.join(univ_all, on="s1_id", how="semi").height / max(univ_all.height, 1)
    mode = a.eval_universe if a.eval_universe != "auto" else ("all" if cov >= 0.5 else "cands")
    universe = univ_all if mode == "all" else univ_all.join(cand_s1, on="s1_id", how="semi")
    log(f"S1 universe: {universe.height:,} ids ({mode}; candidates cover {cov:.1%} of the "
        f"{univ_all.height:,} gt S1 ids in countries {sorted(cand_cks)})")
    if mode == "cands":
        print("WARNING: candidate table covers < 50% of the S1 ids: assuming blocking ran on an S1 subsample. "
              "Pool-side competition features (c_p_*) then see fewer competing S1 records than at test "
              "time; prefer blocking the full train S1 or pass --drop-features c_p_n,c_p_rank,c_p_gap,"
              "c_p_margin,c_p_n_rel.", file=sys.stderr)
    if a.max_s1 and a.max_s1 < universe.height:
        universe = universe.sample(n=a.max_s1, seed=a.seed, shuffle=False)
    holdout = country_key(a.holdout_country) if a.holdout_country else None
    if holdout is not None and universe.filter(pl.col("ck") == holdout).height == 0:
        raise SystemExit(f"--holdout-country {a.holdout_country!r} ({holdout}) not among {sorted(cand_cks)}")
    by_c = dict(universe.group_by("ck").len().iter_rows())
    log(f"evaluated S1 ids: {universe.height:,} {by_c}")

    # ---- features (competition context = full candidate table)
    t = time.time()
    feats = build_features(cands, s1_tab, pool_tab, idf, n_jobs=a.workers, task_rows=a.task_rows,
                           keep_s1=universe.get_column("s1_id"))
    timings["features"] = time.time() - t
    del cands, s1_tab, pool_tab, idf

    # ---- labels
    pairs = pl.read_parquet(a.pairs)
    pairs = pairs.rename({pairs.columns[0]: "s1_id", pairs.columns[1]: "cand_id"}).select("s1_id", "cand_id")
    pairs = pairs.join(universe.select("s1_id"), on="s1_id", how="semi").unique()
    keys = pl.from_arrow(pa.table({"s1_id": _as_arrow(feats["s1_id"]), "cand_id": _as_arrow(feats["cand_id"])}))
    y = (keys.with_row_index("_i").join(pairs.with_columns(pl.lit(1, dtype=pl.Int8).alias("y")),
                                        on=["s1_id", "cand_id"], how="left")
         .sort("_i").get_column("y").fill_null(0).to_numpy().astype(np.int8))
    del keys
    log(f"labels: {int(y.sum()):,} positive of {len(y):,} rows ({y.mean():.4f}); gt pairs of evaluated S1: {pairs.height:,}")

    # ---- truth, groups
    uids = universe.get_column("s1_id")
    gsub = gt.join(universe.select("s1_id"), on="s1_id", how="inner")
    truth = {s: set(m or ()) for s, m in zip(gsub.get_column("s1_id").to_list(), gsub.get_column("matched").to_list())}
    groups = dict(zip(uids.to_list(), universe.get_column("ck").to_list()))
    del gt, gsub

    feat_cols = [f for f in feature_columns(feats) if f not in set(filter(None, a.drop_features.split(",")))]
    cat_cols = [c for c in feat_cols if isinstance(feats[c].dtype, pd.CategoricalDtype)]
    X = feats[feat_cols]
    s1_rank = feats["c_s1_rank"].to_numpy()
    s1r = feats["s1_row"].to_numpy()
    n = len(feats)
    boosters, model_files, metrics = [], [], {"config": vars(a), "universe_mode": mode, "n_eval_s1": len(truth),
                                                  "eval_s1_by_country": by_c, "n_rows": n, "n_pos": int(y.sum())}

    from sklearn.isotonic import IsotonicRegression

    t = time.time()
    if holdout is None:
        # ---- k-fold by S1 id
        u_rows, inv = np.unique(s1r, return_inverse=True)
        fold_u = rng.permutation(len(u_rows)) % a.folds
        inner_u = rng.random(len(u_rows)) < a.inner_val_frac
        fold = fold_u[inv]
        inner = inner_u[inv]
        oof = np.full(n, np.nan)
        best_iters = []
        for k in range(a.folds):
            log(f"fold {k + 1}/{a.folds}")
            te = np.flatnonzero(fold == k)
            tr_all = np.flatnonzero(fold != k)
            va = tr_all[inner[tr_all]]
            tr = tr_all[~inner[tr_all]]
            tr, w = _sample_negatives(tr, y, s1_rank, a.neg_ratio, a.hard_neg_rank, rng)
            b = _fit(X, y, tr, w, va, a, cat_cols, restrict_cats=False)
            oof[te] = predict_raw([b], X.iloc[te], feat_cols, num_threads=a.workers)
            best_iters.append(b.best_iteration)
            fn = f"model_fold{k}.txt"
            b.save_model(os.path.join(a.out_dir, fn), num_iteration=b.best_iteration)
            boosters.append(b)
            model_files.append(fn)
        raw_eval_rows = np.arange(n)
        raw = oof
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw, y)
        cal = iso.predict(raw)
        metrics["best_iterations"] = best_iters
        if a.refit:
            import lightgbm as lgb

            rounds = int(np.mean(best_iters) * 1.1) + 1
            log(f"refit on all rows for {rounds} rounds")
            tr, w = _sample_negatives(np.arange(n), y, s1_rank, a.neg_ratio, a.hard_neg_rank, rng)
            dtr = lgb.Dataset(X.iloc[tr], label=y[tr], weight=w, categorical_feature=cat_cols or "auto")
            bfull = lgb.train(_params(a), dtr, num_boost_round=rounds)
            bfull.save_model(os.path.join(a.out_dir, "model_full.txt"))
            boosters, model_files = [bfull], ["model_full.txt"]
        oof_fold = fold
    else:
        # ---- leave-one-country-out
        cc = feats["country"]
        ck_row = np.array([country_key(str(c)) for c in cc.cat.categories] + [""], dtype=object)[cc.cat.codes.to_numpy()]
        ev = np.flatnonzero(ck_row == holdout)
        tr_all = np.flatnonzero(ck_row != holdout)
        u_rows, inv = np.unique(s1r[tr_all], return_inverse=True)
        inner = (rng.random(len(u_rows)) < a.inner_val_frac)[inv]
        va = tr_all[inner]
        tr = tr_all[~inner]
        log(f"holdout {holdout}: train {len(tr):,} rows, early-stop/calibration {len(va):,} rows, eval {len(ev):,} rows")
        tr, w = _sample_negatives(tr, y, s1_rank, a.neg_ratio, a.hard_neg_rank, rng)
        b = _fit(X, y, tr, w, va, a, cat_cols, restrict_cats=True)
        b.save_model(os.path.join(a.out_dir, "model_holdout.txt"), num_iteration=b.best_iteration)
        boosters, model_files = [b], ["model_holdout.txt"]
        raw_va = predict_raw([b], X.iloc[va], feat_cols, num_threads=a.workers)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_va, y[va])
        raw_eval_rows = ev
        raw = np.full(n, np.nan)
        raw[ev] = predict_raw([b], X.iloc[ev], feat_cols, num_threads=a.workers)
        cal = np.full(n, np.nan)
        cal[ev] = iso.predict(raw[ev])
        metrics["best_iterations"] = [b.best_iteration]
        oof_fold = np.zeros(n, dtype=np.int8)
        oof_fold[ev] = -1
        oof_fold[va] = -2
        # restrict the evaluated S1 set to the held-out country
        truth = {k: v for k, v in truth.items() if groups.get(k) == holdout}
    timings["train"] = time.time() - t

    # ---- evaluation on S1 ids
    t = time.time()
    ctx = EvalContext(feats, raw_eval_rows, y, truth, groups, a)
    tag = f"holdout {holdout}" if holdout else f"{a.folds}-fold OOF"
    metrics["eval"] = evaluate(tag, ctx, cal[raw_eval_rows], raw[raw_eval_rows])
    if holdout is not None:
        iso_o = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw[ev], y[ev])
        s_or = ctx.decode(iso_o.predict(raw[ev]))[0]
        metrics["eval"]["macro_f05_oracle_calibration"] = s_or
        print(f"  holdout with oracle (in-country) calibration: {s_or:.5f}  "
              f"(calibration transfer loss {s_or - metrics['eval']['macro_f05']:+.5f})")
    timings["eval"] = time.time() - t

    # ---- importance
    imp = pd.DataFrame({"feature": feat_cols})
    imp["gain"] = np.mean([bb.feature_importance("gain") for bb in boosters], axis=0)
    imp["split"] = np.mean([bb.feature_importance("split") for bb in boosters], axis=0)
    imp["gain_pct"] = 100 * imp["gain"] / max(imp["gain"].sum(), 1e-12)
    imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
    imp.to_csv(os.path.join(a.out_dir, "importance.csv"), index=False)
    print("\nfeature importance (gain %, top 40):")
    for r in imp.head(40).itertuples():
        print(f"  {r.feature:22s} {r.gain_pct:6.2f}%  splits {r.split:8.0f}")
    metrics["importance_top"] = imp.head(40).to_dict(orient="records")

    # ---- save
    with open(os.path.join(a.out_dir, "calibrator.pkl"), "wb") as fh:
        pickle.dump(iso, fh)
    meta = {"features": feat_cols, "categorical": cat_cols, "models": model_files, "calibrator": "calibrator.pkl",
            "decode": {"min_prob": a.min_prob, "max_k": a.max_k}, "mode": "holdout" if holdout else "kfold",
            "holdout_country": holdout, "train_config": vars(a)}
    with open(os.path.join(a.out_dir, "features.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    oof_tab = pa.table({"s1_id": _as_arrow(feats["s1_id"]), "cand_id": _as_arrow(feats["cand_id"]),
                        "label": pa.array(y), "raw": pa.array(raw.astype(np.float32)),
                        "cal": pa.array(cal.astype(np.float32)), "fold": pa.array(np.asarray(oof_fold, dtype=np.int8))})
    import pyarrow.parquet as pq

    pq.write_table(oof_tab, os.path.join(a.out_dir, "oof.parquet"), compression="zstd")
    timings["total"] = time.time() - t_all
    metrics["timings_s"] = {k: round(v, 1) for k, v in timings.items()}
    with open(os.path.join(a.out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"saved models {model_files}, calibrator, features.json, metrics.json, oof.parquet to {a.out_dir}; "
        f"timings {metrics['timings_s']}")
    return metrics


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cands", required=True, help="blocking candidates parquet (train)")
    ap.add_argument("--norm-dir", required=True, help="dir with <s1-table>.parquet and <pool-tables>.parquet")
    ap.add_argument("--pairs", required=True, help="pairs.parquet (a=s1_id, b=cand_id)")
    ap.add_argument("--gt", required=True, help="gt.parquet (source1_entity_id, matched_entity_ids)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--s1-table", default="s1")
    ap.add_argument("--pool-tables", default="s2,s3")
    ap.add_argument("--max-s1", type=int, default=0, help="evaluate/train on a random sample of N S1 ids")
    ap.add_argument("--holdout-country", default=None, help="leave-one-country-out: train on the others, score X")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--eval-universe", choices=["auto", "all", "cands"], default="auto")
    ap.add_argument("--neg-ratio", type=float, default=0.0,
                    help="keep ~R negatives per positive in training folds (0 = keep all); weighted 1/q")
    ap.add_argument("--hard-neg-rank", type=int, default=3, help="negatives with S1 base rank <= this are always kept")
    ap.add_argument("--inner-val-frac", type=float, default=0.1, help="share of training S1 ids used for early stopping")
    ap.add_argument("--drop-features", default="", help="comma-separated feature names to exclude")
    ap.add_argument("--refit", action="store_true", help="also train one model on all rows and use it for predict")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--task-rows", type=int, default=50_000)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=127)
    ap.add_argument("--min-data-in-leaf", type=int, default=200)
    ap.add_argument("--feature-fraction", type=float, default=0.8)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--early-stop", type=int, default=100)
    ap.add_argument("--log-period", type=int, default=100)
    ap.add_argument("--min-prob", type=float, default=0.0, help="decode: never predict a candidate with p < this")
    ap.add_argument("--max-k", type=int, default=None, help="decode: cap on matches per S1")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv=None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
