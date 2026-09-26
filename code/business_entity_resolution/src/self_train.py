"""LOCO self-training: pseudo-label the unseen (held-out) country with a model trained on the other
country, retrain on labelled source + confident pseudo-labelled target, re-score the target.

    AMLC_FREQ_RATE=1 python -m src.self_train --cands ROOT/dense/train_cands_scored.parquet \
        --norm-dir ROOT/norm --pairs ROOT/parquet/pairs.parquet --gt ROOT/parquet/gt.parquet \
        --folds-file ROOT/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 \
        --eval-universe cands --out-dir ROOT/exp26/self_train/run --holdouts India,US \
        --target-weights 1.0 --st-rounds 2 --workers 5

Protocol (per held-out country X; nothing uses X labels except the scoring lines)
  round 0  = train_matcher --holdout-country X: 5 fold models on the source countries (same inner
             early-stopping split, same seeds), isotonic on source OOF, target raw = mean of the fold
             models, cal = iso(raw). Also 'round0_single': target fold k scored by fold model k only
             (the same out-of-fold prediction shape the later rounds use).
  pseudo   = on target rows, from the previous round's calibrated probabilities:
             positive = selected by expected-F0.5 decode + one-parent AND cal >= --pos-cal,
             negative = cal <= --neg-cal, everything else unlabelled (never trained on).
  round r  = fold model k trains on source rows of folds != k (minus the inner early-stopping ids,
             which stay the early-stopping set: TRUE source labels only) + pseudo-labelled target
             rows of folds != k (weight --target-weights); it predicts source fold k (OOF ->
             isotonic, fit on SOURCE OOF only) and target fold k (so every target prediction is
             out-of-fold w.r.t. its own pseudo-label).
  scoring  = decode + one-parent + macro F0.5 over all target S1 ids with the real labels
             (train_matcher.evaluate), plus diagnostics: oracle calibration, logit shifts, empty rate,
             true precision of the pseudo-labels.

Outputs (--out-dir): results.jsonl (one line per round), <holdout>/round0.npz (reused by
--reuse-round0), <holdout>/w<weight>_r<round>_target.parquet (target rows: raw, cal, pseudo label),
feature cache (--feats-cache) shared by every invocation with the same data flags.
"""
from __future__ import annotations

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

from src.features import _arrow_series, build_features, build_idf_tables, feature_columns, log  # noqa: E402
from src.normalize import country_key  # noqa: E402
from src.train_matcher import (EvalContext, _as_arrow, _fit, _sample_negatives, build_parser,  # noqa: E402
                               evaluate, load_or_make_folds, load_tables, predict_raw, read_cands, read_gt)

SHIFTS = [-1.0, -0.5, 0.5]


# ----------------------------------------------------------------------------------------------
# Universe + features (identical to train_matcher.run)
# ----------------------------------------------------------------------------------------------
def build_universe(a, cands: pl.DataFrame, s1_tab, gt: pl.DataFrame, folds_df: pl.DataFrame) -> pl.DataFrame:
    s1_meta = pl.from_arrow(s1_tab.select(["entity_id", "country"])).rename({"entity_id": "s1_id"})
    ck_map = {c: country_key(c) for c in s1_meta.get_column("country").fill_null("").unique().to_list()}
    s1_meta = s1_meta.with_columns(pl.col("s1_id").cast(pl.Utf8),
                                   pl.col("country").fill_null("").replace_strict(ck_map, return_dtype=pl.Utf8)
                                   .alias("ck")).unique("s1_id", keep="first")
    cand_s1 = cands.select(pl.col("s1_id").cast(pl.Utf8)).unique()
    cand_meta = cand_s1.join(s1_meta, on="s1_id", how="inner")
    cand_cks = set(cand_meta.get_column("ck").unique().to_list())
    univ_all = s1_meta.filter(pl.col("ck").is_in(list(cand_cks))).join(gt.select("s1_id"), on="s1_id", how="semi")
    cov = cand_meta.join(univ_all, on="s1_id", how="semi").height / max(univ_all.height, 1)
    mode = a.eval_universe if a.eval_universe != "auto" else ("all" if cov >= 0.5 else "cands")
    universe = (univ_all if mode == "all" else univ_all.join(cand_s1, on="s1_id", how="semi")).sort("s1_id")
    log(f"S1 universe: {universe.height:,} ids ({mode}; candidates cover {cov:.1%} of the "
        f"{univ_all.height:,} gt S1 ids in countries {sorted(cand_cks)})")
    if a.max_s1 and a.max_s1 < universe.height:
        universe = universe.sample(n=a.max_s1, seed=a.seed, shuffle=False)
    universe = universe.join(folds_df, on="s1_id", how="left")
    log(f"evaluated S1 ids: {universe.height:,} {dict(universe.group_by('ck').len().iter_rows())}")
    return universe


def save_feats(feats: pd.DataFrame, path: str) -> None:
    import pyarrow.feather as feather

    cols = {}
    for c in feats.columns:
        if c in ("s1_id", "cand_id"):
            cols[c] = _as_arrow(feats[c])
        elif c == "country":
            cols["country"] = pa.array(feats[c].cat.codes.to_numpy().astype(np.int32))
        else:
            cols[c] = pa.array(feats[c].to_numpy())
    tmp = path + ".tmp"
    feather.write_feather(pa.table(cols), tmp, compression="lz4")
    with open(path + ".json", "w") as fh:
        json.dump({"columns": list(feats.columns), "country_categories": list(feats["country"].cat.categories)}, fh)
    os.replace(tmp, path)
    log(f"feature cache written: {path} ({os.path.getsize(path) / 1e9:.2f} GB)")


def load_feats(path: str) -> pd.DataFrame:
    import pyarrow.feather as feather

    meta = json.load(open(path + ".json"))
    t = feather.read_table(path, memory_map=False)
    cols = meta["columns"]
    num = [c for c in cols if c not in ("s1_id", "cand_id", "s1_row", "pool_row", "country")]
    M = np.empty((t.num_rows, len(num)), dtype=np.float32)
    for j, c in enumerate(num):
        M[:, j] = t.column(c).to_numpy()
    df = pd.DataFrame(M, columns=num, copy=False)
    codes = t.column("country").to_numpy()
    df["country"] = pd.Categorical.from_codes(codes, categories=meta["country_categories"])
    df.insert(0, "pool_row", t.column("pool_row").to_numpy().astype(np.int32))
    df.insert(0, "s1_row", t.column("s1_row").to_numpy().astype(np.int32))
    df.insert(0, "cand_id", _arrow_series(t.column("cand_id"), "cand_id"))
    df.insert(0, "s1_id", _arrow_series(t.column("s1_id"), "s1_id"))
    assert list(df.columns) == cols, "feature cache column order mismatch"
    log(f"feature cache loaded: {path} ({len(df):,} rows)")
    return df


# ----------------------------------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------------------------------
def detail(ctx: EvalContext, cal: np.ndarray) -> dict:
    score, sel, pred, sc, _ = ctx.decode(cal)
    n = len(ctx.truth)
    n_true = sum(len(v) for v in ctx.truth.values())
    tp = int((sel & (ctx.y == 1)).sum())
    npred = int(sel.sum())
    return {"macro_f05": score, "pred_empty_rate": 1.0 - sum(1 for v in pred.values() if v) / n,
            "true_empty_rate": sum(1 for v in ctx.truth.values() if not v) / n,
            "pair_precision": tp / max(npred, 1), "pair_recall": tp / max(n_true, 1), "pred_per_s1": npred / n,
            "_sel": sel}


def shift_scores(ctx: EvalContext, cal: np.ndarray) -> dict:
    c = np.clip(cal.astype(np.float64), 1e-7, 1 - 1e-7)
    lg = np.log(c / (1 - c))
    return {f"{s:+.2f}": ctx.decode(1 / (1 + np.exp(-(lg + s))))[0] for s in SHIFTS}


def pseudo_labels(ctx: EvalContext, cal: np.ndarray, pos_cal: float, neg_cal: float, neg_mode: str = "cal",
                  unsel_max_cal: float = 0.5) -> tuple[np.ndarray, dict]:
    """-1 unlabelled / 0 negative / 1 positive for the target rows of ctx (label-free), + diagnostics that
    use the true labels (reporting only).
    neg_mode 'cal': negative = cal <= neg_cal (the task spec).
    neg_mode 'unselected': also rows NOT selected by decode + one-parent with cal <= unsel_max_cal
    (keeps the target's hard negatives, incl. one-parent losers, in the pseudo-labelled set)."""
    sel = ctx.decode(cal)[1]
    pl_ = np.full(len(cal), -1, dtype=np.int8)
    pl_[cal <= neg_cal] = 0
    if neg_mode == "unselected":
        pl_[~sel & (cal <= unsel_max_cal)] = 0
    pl_[sel & (cal >= pos_cal)] = 1
    y = ctx.y
    pos, neg = pl_ == 1, pl_ == 0
    d = {"n_rows": int(len(cal)), "n_pos": int(pos.sum()), "n_neg": int(neg.sum()), "n_unlab": int((pl_ < 0).sum()),
         "pos_true_precision": float(y[pos].mean()) if pos.any() else float("nan"),
         "neg_true_precision": float(1 - y[neg].mean()) if neg.any() else float("nan"),
         "true_pos_rows": int(y.sum()), "pos_recall_of_true": float((pos & (y == 1)).sum() / max(y.sum(), 1)),
         "true_pos_in_neg": int((neg & (y == 1)).sum()), "true_pos_in_unlab": int(((pl_ < 0) & (y == 1)).sum()),
         "n_selected": int(sel.sum())}
    log(f"   pseudo-labels: {d['n_pos']:,} pos (true precision {d['pos_true_precision']:.4f}, covers "
        f"{d['pos_recall_of_true']:.3f} of true pos rows), {d['n_neg']:,} neg (true neg share "
        f"{d['neg_true_precision']:.5f}, {d['true_pos_in_neg']:,} true pos inside), {d['n_unlab']:,} unlabelled "
        f"({d['true_pos_in_unlab']:,} true pos inside)")
    return pl_, d


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
def run(a) -> None:
    t_all = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    res_path = os.path.join(a.out_dir, "results.jsonl")

    cands = read_cands(a.cands)
    s1_tab, pool_tab = load_tables(a.norm_dir, a.s1_table, a.pool_tables)
    gt = read_gt(a.gt)
    folds_df = load_or_make_folds(a, gt.get_column("s1_id").to_list())
    universe = build_universe(a, cands, s1_tab, gt, folds_df)

    t = time.time()
    if a.feats_cache and os.path.exists(a.feats_cache):
        feats = load_feats(a.feats_cache)
    else:
        idf = build_idf_tables(s1_tab)
        feats = build_features(cands, s1_tab, pool_tab, idf, n_jobs=a.workers, task_rows=a.task_rows,
                               keep_s1=universe.get_column("s1_id"))
        if a.feats_cache:
            save_feats(feats, a.feats_cache)
    t_feat = time.time() - t
    del cands, s1_tab, pool_tab

    pairs = pl.read_parquet(a.pairs)
    pairs = pairs.rename({pairs.columns[0]: "s1_id", pairs.columns[1]: "cand_id"}).select(
        pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8))
    pairs = pairs.join(universe.select("s1_id"), on="s1_id", how="semi").unique()
    keys = pl.from_arrow(pa.table({"s1_id": _as_arrow(feats["s1_id"]), "cand_id": _as_arrow(feats["cand_id"])}))
    lab = (keys.with_row_index("_i")
           .join(pairs.with_columns(pl.lit(1, dtype=pl.Int8).alias("y")), on=["s1_id", "cand_id"], how="left")
           .join(universe.select("s1_id", "fold", "ck"), on="s1_id", how="left").sort("_i"))
    y = lab.get_column("y").fill_null(0).to_numpy().astype(np.int8)
    fold_row = lab.get_column("fold").fill_null(-9).to_numpy().astype(np.int16)
    ck_row = lab.get_column("ck").fill_null("").to_numpy()
    del keys, lab
    log(f"labels: {int(y.sum()):,} positive of {len(y):,} rows; features {t_feat:.0f}s")

    gsub = gt.join(universe.select("s1_id"), on="s1_id", how="inner")
    truth = {s: set(m or ()) for s, m in zip(gsub.get_column("s1_id").to_list(), gsub.get_column("matched").to_list())}
    groups = dict(zip(universe.get_column("s1_id").to_list(), universe.get_column("ck").to_list()))
    del gt, gsub

    feat_cols = [f for f in feature_columns(feats) if f not in set(filter(None, a.drop_features.split(",")))]
    cat_cols = [c for c in feat_cols if isinstance(feats[c].dtype, pd.CategoricalDtype)]
    log(f"{len(feat_cols)} features, categorical {cat_cols}")
    X = feats[feat_cols]
    s1_rank = feats["c_s1_rank"].to_numpy()
    s1r = feats["s1_row"].to_numpy()
    n = len(feats)
    u_rows, inv = np.unique(s1r, return_inverse=True)
    inner = (np.random.default_rng(a.seed + 1).random(len(u_rows)) < a.inner_val_frac)[inv]
    weights = [float(w) for w in a.target_weights.split(",") if w.strip()]

    from sklearn.isotonic import IsotonicRegression

    def iso_fit(raw, rows):
        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw[rows], y[rows])

    for hname in [h.strip() for h in a.holdouts.split(",") if h.strip()]:
        holdout = country_key(hname)
        hdir = os.path.join(a.out_dir, hname)
        os.makedirs(hdir, exist_ok=True)
        is_src = (ck_row != holdout) & (ck_row != "")
        is_tgt = ck_row == holdout
        src_rows = np.flatnonzero(is_src & (fold_row >= 0))
        ev = np.flatnonzero(is_tgt)
        fold_ev = fold_row[ev]
        if len(ev) == 0 or len(src_rows) == 0:
            raise SystemExit(f"holdout {hname}: no target or no source rows")
        if (fold_ev < 0).any():
            raise SystemExit(f"holdout {hname}: {(fold_ev < 0).sum()} target rows without a fold")
        ev_truth = {k: s for k, s in truth.items() if groups.get(k) == holdout}
        tr_truth = {k: s for k, s in truth.items() if groups.get(k) != holdout}
        ctx_ev = EvalContext(feats, ev, y, ev_truth, groups, a)
        ctx_src = EvalContext(feats, src_rows, y, tr_truth, groups, a)
        log(f"==== holdout {hname} ({holdout}): target {len(ev_truth):,} S1 / {len(ev):,} rows, "
            f"source {len(tr_truth):,} S1 / {len(src_rows):,} rows")

        def report(rnd: str, w, raw_t: np.ndarray, cal_t: np.ndarray, oof_src: np.ndarray, iso, extra: dict,
                   secs: float) -> np.ndarray:
            r = evaluate(f"{hname}/w{w}/{rnd}", f"self-training {rnd}, target weight {w}", ctx_ev, cal_t, raw_t,
                         sweep=False)
            d = detail(ctx_ev, cal_t)
            d.pop("_sel")
            iso_o = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(raw_t, ctx_ev.y)
            oracle = ctx_ev.decode(iso_o.predict(raw_t))[0]
            shifts = shift_scores(ctx_ev, cal_t)
            src_score = ctx_src.decode(iso.predict(oof_src[src_rows]))[0]
            line = {"holdout": hname, "target_weight": w, "round": rnd, "macro_f05": r["macro_f05"],
                    "target_auc_cal": r["pair_cal"].get("auc"), "target_logloss_cal": r["pair_cal"].get("logloss"),
                    "target_auc_raw": r.get("pair_raw", {}).get("auc"),
                    "expected_f05": r["expected_f05_mean_all"], "oracle_calibration_f05": oracle,
                    "shift_f05": shifts, "source_oof_f05": src_score,
                    **{k: v for k, v in d.items() if k != "macro_f05"}, **extra, "round_seconds": round(secs, 1),
                    "config": {k: getattr(a, k) for k in ("cands", "norm_dir", "max_s1", "eval_universe", "folds_file",
                                                          "pos_cal", "neg_cal", "neg_mode", "unsel_max_cal", "workers", "seed", "lr", "leaves",
                                                          "drop_features")},
                    "freq_rate": os.environ.get("AMLC_FREQ_RATE", "0")}
            with open(res_path, "a") as fh:
                fh.write(json.dumps(line, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
            log(f"RESULT {hname} w={w} {rnd}: target macro F0.5 {r['macro_f05']:.5f} | oracle-cal {oracle:.5f} | "
                f"shifts {shifts} | source OOF {src_score:.5f} | pred-empty {d['pred_empty_rate']:.4f} vs true "
                f"{d['true_empty_rate']:.4f} | {secs:.0f}s")
            return cal_t

        # ---------------- round 0 (standard LOCO)
        t = time.time()
        r0_path = os.path.join(a.round0_dir or a.out_dir, hname, "round0.npz")
        if (a.reuse_round0 or a.round0_dir) and os.path.exists(r0_path):
            z = np.load(r0_path)
            assert int(z["n"]) == n
            oof0, raw0, raw0s = z["oof"], z["raw_eval"], z["raw_single"]
            log(f"round 0 reused from {r0_path}")
            r0_secs = float(z["secs"])
        else:
            oof0 = np.full(n, np.nan)
            raw0 = np.zeros(n)
            raw0s = np.full(n, np.nan)
            its = []
            for k in range(a.folds):
                te = np.flatnonzero(is_src & (fold_row == k))
                tr_all = np.flatnonzero(is_src & (fold_row != k))
                va = tr_all[inner[tr_all]]
                tr = tr_all[~inner[tr_all]]
                log(f"[r0 {hname}] fold {k + 1}/{a.folds}: fit {len(tr):,} rows, early-stop {len(va):,}, "
                    f"predict {len(te):,} + target {len(ev):,}")
                tr, w_tr = _sample_negatives(tr, y, s1_rank, a.neg_ratio, a.hard_neg_rank, rng)
                b = _fit(X, y, tr, w_tr, va, a, cat_cols)
                its.append(b.best_iteration)
                if len(te):
                    oof0[te] = predict_raw([b], X.iloc[te], feat_cols, num_threads=a.workers)
                pk = predict_raw([b], X.iloc[ev], feat_cols, num_threads=a.workers)
                raw0[ev] += pk / a.folds
                m = fold_ev == k
                raw0s[ev[m]] = pk[m]
            r0_secs = time.time() - t
            np.savez(r0_path, n=n, oof=oof0, raw_eval=raw0, raw_single=raw0s, secs=r0_secs, best_iters=np.array(its))
            log(f"round 0 trained in {r0_secs:.0f}s, best iterations {its}")
        iso0 = iso_fit(oof0, src_rows)
        cal0 = iso0.predict(raw0[ev])
        if not ((a.reuse_round0 or a.round0_dir) and os.path.exists(os.path.join(hdir, "round0.done"))):
            report("round0", "-", raw0[ev], cal0, oof0, iso0, {}, r0_secs)
            report("round0_single", "-", raw0s[ev], iso0.predict(raw0s[ev]), oof0, iso0, {}, r0_secs)
            open(os.path.join(hdir, "round0.done"), "w").close()

        # ---------------- self-training rounds
        for tw in weights:
            prev_cal = cal0
            for rnd in range(1, a.st_rounds + 1):
                t = time.time()
                plab, pdiag = pseudo_labels(ctx_ev, prev_cal, a.pos_cal, a.neg_cal, a.neg_mode, a.unsel_max_cal)
                y_tr = y.copy()
                y_tr[ev] = np.where(plab >= 0, plab, 0).astype(np.int8)  # target rows: pseudo labels ONLY
                use_t = np.zeros(n, dtype=bool)
                use_t[ev[plab >= 0]] = True
                wrow = np.ones(n, dtype=np.float32)
                wrow[ev] = tw
                oof = np.full(n, np.nan)
                raw_t = np.full(len(ev), np.nan)
                its = []
                for k in range(a.folds):
                    te = np.flatnonzero(is_src & (fold_row == k))
                    tr_all = np.flatnonzero(is_src & (fold_row != k))
                    va = tr_all[inner[tr_all]]
                    tr_s = tr_all[~inner[tr_all]]
                    tr_s, _ = _sample_negatives(tr_s, y, s1_rank, a.neg_ratio, a.hard_neg_rank, rng)
                    tr_t = np.flatnonzero(use_t & (fold_row != k) & (fold_row >= 0))
                    tr = np.sort(np.concatenate([tr_s, tr_t]))
                    log(f"[r{rnd} {hname} w={tw}] fold {k + 1}/{a.folds}: fit {len(tr_s):,} source + {len(tr_t):,} "
                        f"pseudo target ({int(y_tr[tr_t].sum()):,} pos) rows, early-stop {len(va):,} source rows")
                    b = _fit(X, y_tr, tr, wrow[tr], va, a, cat_cols)
                    its.append(b.best_iteration)
                    oof[te] = predict_raw([b], X.iloc[te], feat_cols, num_threads=a.workers)
                    m = fold_ev == k
                    raw_t[m] = predict_raw([b], X.iloc[ev[m]], feat_cols, num_threads=a.workers)
                assert not np.isnan(raw_t).any()
                iso = iso_fit(oof, src_rows)
                cal_t = iso.predict(raw_t)
                secs = time.time() - t
                extra = {"pseudo": pdiag, "best_iters": its}
                report(f"round{rnd}", tw, raw_t, cal_t, oof, iso, extra, secs)
                import pyarrow.parquet as pq
                take = pa.array(ev, pa.int64())
                pq.write_table(pa.table({"s1_id": _as_arrow(feats["s1_id"]).take(take),
                                         "cand_id": _as_arrow(feats["cand_id"]).take(take),
                                         "label": pa.array(y[ev]), "raw": pa.array(raw_t.astype(np.float32)),
                                         "cal": pa.array(cal_t.astype(np.float32)), "pseudo_in": pa.array(plab),
                                         "fold": pa.array(fold_ev.astype(np.int8))}),
                               os.path.join(hdir, f"w{tw}_r{rnd}_target.parquet"), compression="zstd")
                prev_cal = cal_t
    log(f"done in {time.time() - t_all:.0f}s")


def main(argv=None) -> int:
    ap = build_parser()
    ap.add_argument("--holdouts", default="India,US", help="comma list of held-out countries, run sequentially")
    ap.add_argument("--target-weights", default="1.0", help="comma list of target pseudo-row sample weights")
    ap.add_argument("--st-rounds", type=int, default=2, help="self-training rounds after round 0")
    ap.add_argument("--pos-cal", type=float, default=0.9)
    ap.add_argument("--neg-cal", type=float, default=0.02)
    ap.add_argument("--feats-cache", default=None, help="feather cache of the feature table (built once)")
    ap.add_argument("--reuse-round0", action="store_true", help="load <out>/<holdout>/round0.npz when present")
    ap.add_argument("--round0-dir", default=None, help="load round 0 from <dir>/<holdout>/round0.npz (same data flags)")
    ap.add_argument("--neg-mode", choices=["cal", "unselected"], default="cal")
    ap.add_argument("--unsel-max-cal", type=float, default=0.5)
    a = ap.parse_args(argv)
    run(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
