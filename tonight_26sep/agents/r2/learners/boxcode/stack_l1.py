"""Level-1 scores over the WHOLE candidate table, for the level-2 context model (src/stack.py).

    AMLC_FREQ_RATE=1 python -m src.stack_l1 --cands ROOT/dense_ft_ce/train_cands_scored.parquet \
        --norm-dir ROOT/norm_v2 --pairs ROOT/parquet/pairs.parquet --gt ROOT/parquet/gt.parquet \
        --folds-file ROOT/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands \
        --exclude-s1 ROOT/ft/out/train_s1_ids.parquet --universe-check ROOT/models/dg_ft_ce/oof.parquet \
        --ref-model-dir ROOT/models/dg_ft_ce --configs 'noce::sim_ce,sim_ce_rank,sim_ce_gap' --out-dir OUT

Why: the level-2 model needs, for every universe pair (s, v), the level-1 probability of every OTHER S1 that
has v as a candidate (vendor-side competition). 80% of those competitors are outside the 300k evaluated universe,
so their pairs are featurised here (the full feature pass on every row of the candidate table, identical code to
train_matcher: src.features.build_features with keep_s1=None) and scored by level-1 models trained on the universe.

Per config NAME:HOLDOUT:DROP (HOLDOUT empty = k-fold on the whole universe, else leave-one-country-out; DROP =
comma list of features removed), exactly train_matcher's protocol: the same universe (--exclude-s1, --max-s1
sample with --seed), the same fold file, the same inner early-stopping split (drawn over the universe's S1 rows
only, as in train_matcher), the same LightGBM parameters. Fold model k is trained on universe training rows of
folds != k and predicts EVERY row of the table.
  <NAME>_oof  = OOF prediction for universe training rows (fold model of their own fold); for every other row
                (S1 outside the universe, held-out country) the mean of the fold models, which never trained on
                that S1. Every value is therefore out-of-sample for its own S1.
  <NAME>_mean = mean of the fold models for every row (diagnostic).
Also (diagnostics / sanity):
  * --universe-check OOF: the universe must equal the S1 set of that OOF parquet (else abort).
  * --ref-model-dir DIR: re-predict universe fold-k rows with DIR/model_fold{k}.txt on this featurisation and
    compare with DIR/oof.parquet raw (verifies the features are identical to the reference model's).
  * per config: train_matcher.evaluate on the universe (kfold_oof or loco:<X>) -> metrics.json.
  * vendor-side aggregates for the universe rows (see vendor_side()), so the consumer does not need the full table.

Outputs (--out-dir): l1_all.parquet (s1_id, cand_id, in_u, fold [-9 = outside universe], ck, label [all rows,
diagnostics only], <NAME>_oof, <NAME>_mean per config), vendor_<NAME>.parquet (universe rows: vendor-side
features), univ_feats.parquet (universe rows: the reference model's top --n-top-feats features),
model_<NAME>_fold{k}.txt, metrics.json.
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
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.decode import decode_arrays  # noqa: E402
from src.features import build_features, build_idf_tables, feature_columns, log  # noqa: E402
from src.normalize import country_key  # noqa: E402
from src.train_matcher import (EvalContext, _as_arrow, _fit, _sample_negatives, build_parser, evaluate,  # noqa: E402
                               load_or_make_folds, load_tables, predict_raw, read_cands, read_gt)


def build_universe(a, cands: pl.DataFrame, s1_tab, gt: pl.DataFrame, folds_df: pl.DataFrame) -> pl.DataFrame:
    """Verbatim logic of train_matcher.run (incl. --exclude-s1 before the --max-s1 sample)."""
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
    if a.exclude_s1:
        excl = pl.read_parquet(a.exclude_s1, columns=["s1_id"]).select(pl.col("s1_id").cast(pl.Utf8)).unique()
        n0 = universe.height
        universe = universe.join(excl, on="s1_id", how="anti")
        log(f"--exclude-s1 {a.exclude_s1}: {excl.height:,} ids listed, universe {n0:,} -> {universe.height:,}")
    if a.max_s1 and a.max_s1 < universe.height:
        universe = universe.sample(n=a.max_s1, seed=a.seed, shuffle=False)
    universe = universe.join(folds_df, on="s1_id", how="left")
    log(f"universe: {universe.height:,} S1 ({mode}) {dict(universe.group_by('ck').len().iter_rows())}")
    return universe, s1_meta


def parse_configs(spec: str) -> list:
    out = []
    for item in [x for x in spec.split(";") if x.strip()]:
        parts = item.split(":")
        name = parts[0].strip()
        hold = parts[1].strip() if len(parts) > 1 else ""
        drop = [d.strip() for d in (parts[2] if len(parts) > 2 else "").split(",") if d.strip()]
        out.append((name, hold or None, drop))
    return out


def vendor_side(keys: pl.DataFrame, p: np.ndarray, in_u: np.ndarray, excl_s1: np.ndarray | None,
                tag: str) -> pl.DataFrame:
    """Vendor-side competition over ALL S1 of the table, for the universe rows.

    For universe row (s, v): over the other S1 s' != s with a row (s', v): best p, sum p, count, count p > 0.5,
    own rank. ``excl_s1`` (bool per row) marks competitor rows to ignore (variant 'noex')."""
    df = keys.with_columns(pl.Series("p", p.astype(np.float32)), pl.Series("in_u", in_u))
    if excl_s1 is not None:
        comp = df.filter(~pl.Series(excl_s1) | pl.col("in_u"))
    else:
        comp = df
    # per vendor: top-2 p with the S1 holding the top-1, sum, count, count > 0.5
    agg = (comp.sort("p", descending=True)
           .group_by("cand_id")
           .agg(pl.col("p").first().alias("_top1"), pl.col("s1_id").first().alias("_top1_s1"),
                pl.col("p").slice(1, 1).first().alias("_top2"), pl.col("p").sum().alias("_sum"),
                pl.len().alias("_n"), (pl.col("p") > 0.5).sum().alias("_n50")))
    u = df.filter(pl.col("in_u")).select("s1_id", "cand_id", "p").join(agg, on="cand_id", how="left")
    best_other = (pl.when(pl.col("_top1_s1") == pl.col("s1_id")).then(pl.col("_top2")).otherwise(pl.col("_top1")))
    u = u.with_columns(
        best_other.fill_null(0.0).alias(f"vs_{tag}_best_other"),
        (pl.col("_sum") - pl.col("p")).alias(f"vs_{tag}_sum_other"),
        (pl.col("_n") - 1).alias(f"vs_{tag}_n_other"),
        (pl.col("_n50") - (pl.col("p") > 0.5).cast(pl.UInt32)).alias(f"vs_{tag}_n50_other"),
    ).with_columns((pl.col("p") - pl.col(f"vs_{tag}_best_other")).alias(f"vs_{tag}_margin"),
                   pl.col("p").alias(f"vs_{tag}_own"))
    return u.select("s1_id", "cand_id", *[c for c in u.columns if c.startswith(f"vs_{tag}_")])


def run(a) -> None:
    t_all = time.time()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    metrics: dict = {"config": vars(a), "freq_rate": os.environ.get("AMLC_FREQ_RATE", "0"), "results": {}}

    cands = read_cands(a.cands)
    s1_tab, pool_tab = load_tables(a.norm_dir, a.s1_table, a.pool_tables)
    gt = read_gt(a.gt)
    log(f"loaded: cands {cands.height:,} rows, S1 {s1_tab.num_rows:,}, pool {pool_tab.num_rows:,}, gt {gt.height:,}")
    idf = build_idf_tables(s1_tab)
    folds_df = load_or_make_folds(a, gt.get_column("s1_id").to_list())
    universe, s1_meta = build_universe(a, cands, s1_tab, gt, folds_df)
    if a.universe_check:
        ref_ids = pl.read_parquet(a.universe_check, columns=["s1_id"]).unique()
        same = (ref_ids.height == universe.height
                and ref_ids.join(universe.select("s1_id"), on="s1_id", how="anti").height == 0)
        log(f"universe check vs {a.universe_check}: {'IDENTICAL' if same else 'DIFFERENT'} "
            f"({ref_ids.height:,} vs {universe.height:,})")
        metrics["universe_identical"] = bool(same)
        if not same:
            raise SystemExit("universe differs from --universe-check")

    t = time.time()
    feats = build_features(cands, s1_tab, pool_tab, idf, n_jobs=a.workers, task_rows=a.task_rows, keep_s1=None)
    metrics["features_s"] = round(time.time() - t, 1)
    del cands, s1_tab, pool_tab, idf
    n = len(feats)

    # ---- universe membership, fold, country, labels (all rows; labels of non-universe rows = diagnostics only)
    pairs = pl.read_parquet(a.pairs)
    pairs = pairs.rename({pairs.columns[0]: "s1_id", pairs.columns[1]: "cand_id"}).select(
        pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8)).unique()
    keys = pl.from_arrow(pa.table({"s1_id": _as_arrow(feats["s1_id"]), "cand_id": _as_arrow(feats["cand_id"])}))
    keys = keys.with_columns(pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8))
    lab = (keys.with_row_index("_i")
           .join(pairs.with_columns(pl.lit(1, dtype=pl.Int8).alias("y")), on=["s1_id", "cand_id"], how="left")
           .join(universe.select("s1_id", "fold"), on="s1_id", how="left")
           .join(s1_meta.select("s1_id", "ck"), on="s1_id", how="left").sort("_i"))
    y = lab.get_column("y").fill_null(0).to_numpy().astype(np.int8)
    fold_row = lab.get_column("fold").fill_null(-9).to_numpy().astype(np.int16)
    ck_row = lab.get_column("ck").fill_null("").to_numpy()
    del lab, pairs
    in_u = fold_row >= 0
    log(f"rows {n:,}: universe {int(in_u.sum()):,} ({int(y[in_u].sum()):,} pos), outside {int((~in_u).sum()):,} "
        f"({int(y[~in_u].sum()):,} pos)")

    # ---- inner early-stopping split: drawn over the universe S1 rows only (identical to train_matcher)
    s1r = feats["s1_row"].to_numpy()
    uidx = np.flatnonzero(in_u)
    u_rows, inv = np.unique(s1r[uidx], return_inverse=True)
    inner = np.zeros(n, dtype=bool)
    inner[uidx] = (np.random.default_rng(a.seed + 1).random(len(u_rows)) < a.inner_val_frac)[inv]
    s1_rank = feats["c_s1_rank"].to_numpy()

    # ---- reference check: identical features -> identical predictions of the reference fold models
    if a.ref_model_dir:
        import lightgbm as lgb
        meta = json.load(open(os.path.join(a.ref_model_dir, "features.json")))
        ref = pl.read_parquet(os.path.join(a.ref_model_dir, "oof.parquet"), columns=["s1_id", "cand_id", "raw", "fold"])
        mine = keys.with_row_index("_i").join(ref, on=["s1_id", "cand_id"], how="inner")
        diffs = []
        for k in range(a.folds):
            sub = mine.filter(pl.col("fold") == k)
            idx = sub.get_column("_i").to_numpy()
            b = lgb.Booster(model_file=os.path.join(a.ref_model_dir, f"model_fold{k}.txt"))
            p = predict_raw([b], feats.iloc[idx], meta["features"], num_threads=a.workers)
            diffs.append(np.abs(p - sub.get_column("raw").to_numpy().astype(np.float64)))
        d = np.concatenate(diffs)
        metrics["ref_check"] = {"rows": int(len(d)), "ref_rows": int(ref.height), "max_abs": float(d.max()),
                                "mean_abs": float(d.mean()), "share_gt_1e-4": float((d > 1e-4).mean()),
                                "share_gt_1e-2": float((d > 1e-2).mean())}
        log(f"REF CHECK vs {a.ref_model_dir}: {metrics['ref_check']}")
        # top features of the reference model for the universe rows (level-2 optional inputs)
        imp = pd.read_csv(os.path.join(a.ref_model_dir, "importance.csv"))
        top = [f for f in imp["feature"].tolist() if f in feats.columns and f != "country"][:a.n_top_feats]
        tb = {"s1_id": _as_arrow(feats["s1_id"]).take(pa.array(uidx)),
              "cand_id": _as_arrow(feats["cand_id"]).take(pa.array(uidx))}
        for f in top:
            tb["f1_" + f] = pa.array(feats[f].to_numpy()[uidx].astype(np.float32))
        pq.write_table(pa.table(tb), os.path.join(a.out_dir, "univ_feats.parquet"), compression="zstd")
        log(f"univ_feats.parquet: {len(uidx):,} rows x {len(top)} reference top features")
        del ref, mine

    out_cols = {"s1_id": _as_arrow(feats["s1_id"]), "cand_id": _as_arrow(feats["cand_id"]),
                "in_u": pa.array(in_u), "fold": pa.array(fold_row.astype(np.int8)), "ck": pa.array(ck_row.astype(str)),
                "label": pa.array(y)}
    excl_row = None
    if a.exclude_s1:
        ex = pl.read_parquet(a.exclude_s1, columns=["s1_id"]).select(pl.col("s1_id").cast(pl.Utf8)).unique()
        excl_row = keys.select(pl.col("s1_id").is_in(ex.get_column("s1_id"))).to_series().to_numpy()
        log(f"rows of --exclude-s1 S1: {int(excl_row.sum()):,}")

    from sklearn.isotonic import IsotonicRegression
    for name, hold, drop in parse_configs(a.configs):
        t = time.time()
        holdout = country_key(hold) if hold else None
        feat_cols = [f for f in feature_columns(feats) if f not in set(drop)]
        missing = set(drop) - set(feature_columns(feats))
        if missing:
            raise SystemExit(f"config {name}: unknown features to drop {sorted(missing)}")
        cat_cols = [c for c in feat_cols if isinstance(feats[c].dtype, pd.CategoricalDtype)]
        X = feats[feat_cols]
        is_train = in_u & ((ck_row != holdout) if holdout else True)
        log(f"=== config {name}: holdout={holdout} drop={drop} -> {len(feat_cols)} features; "
            f"train rows {int(is_train.sum()):,}")
        oof = np.full(n, np.nan)
        mean = np.zeros(n)
        its = []
        for k in range(a.folds):
            te = np.flatnonzero(is_train & (fold_row == k))
            tr_all = np.flatnonzero(is_train & (fold_row != k))
            va = tr_all[inner[tr_all]]
            tr = tr_all[~inner[tr_all]]
            log(f"[{name}] fold {k + 1}/{a.folds}: fit {len(tr):,}, early-stop {len(va):,}, OOF {len(te):,}, "
                f"predict all {n:,}")
            tr, w = _sample_negatives(tr, y, s1_rank, a.neg_ratio, a.hard_neg_rank, rng)
            b = _fit(X, y, tr, w, va, a, cat_cols)
            its.append(int(b.best_iteration))
            b.save_model(os.path.join(a.out_dir, f"model_{name}_fold{k}.txt"), num_iteration=b.best_iteration)
            pk = predict_raw([b], X, feat_cols, chunk_rows=4_000_000, num_threads=a.workers)
            mean += pk / a.folds
            oof[te] = pk[te]
            del pk
        tr_rows = np.flatnonzero(is_train)
        oof_all = np.where(is_train, oof, mean)
        assert not np.isnan(oof_all).any()
        out_cols[f"{name}_oof"] = pa.array(oof_all.astype(np.float32))
        out_cols[f"{name}_mean"] = pa.array(mean.astype(np.float32))
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof[tr_rows], y[tr_rows])
        res = {"best_iterations": its, "n_features": len(feat_cols), "drop": drop, "holdout": holdout,
               "train_s": round(time.time() - t, 1)}
        # headline of this level-1 on the universe (train_matcher protocol)
        groups = dict(universe.select("s1_id", "ck").iter_rows())
        gsub = gt.join(universe.select("s1_id"), on="s1_id", how="inner")
        truth_all = {s: set(m or ()) for s, m in zip(gsub.get_column("s1_id").to_list(),
                                                     gsub.get_column("matched").to_list())}
        if holdout is None:
            ctx = EvalContext(feats, tr_rows, y, truth_all, groups, a)
            r = evaluate(f"{name}/kfold_oof", "k-fold OOF on the universe", ctx, iso.predict(oof[tr_rows]),
                         oof[tr_rows], sweep=False)
        else:
            ev = np.flatnonzero(in_u & (ck_row == holdout))
            ev_truth = {s: v for s, v in truth_all.items() if groups.get(s) == holdout}
            ctx = EvalContext(feats, ev, y, ev_truth, groups, a)
            r = evaluate(f"{name}/loco:{holdout}", "mean of fold models trained on the other country",
                         ctx, iso.predict(mean[ev]), mean[ev], sweep=False)
            tr_truth = {s: v for s, v in truth_all.items() if groups.get(s) != holdout}
            ctx2 = EvalContext(feats, tr_rows, y, tr_truth, groups, a)
            res["train_oof_macro_f05"] = ctx2.decode(iso.predict(oof[tr_rows]))[0]
        res.update({k: r[k] for k in ("macro_f05", "expected_f05_mean_all", "pair_cal", "pair_raw")})
        res["breakdown"] = r["breakdown"]
        # diagnostics outside the universe (labels used for reporting only): pair AUC / calibration by S1 group
        from sklearn.metrics import roc_auc_score
        diag = {}
        grp = {"universe_train": is_train, "outside_universe": ~in_u}
        if excl_row is not None:
            grp["outside_excluded_s1"] = ~in_u & excl_row
            grp["outside_other_s1"] = ~in_u & ~excl_row
        if holdout is not None:
            grp["holdout_country_all"] = ck_row == holdout
        for g, m in grp.items():
            yy, pp = y[m], oof_all[m]
            if 0 < yy.sum() < len(yy):
                hi = pp > 0.5
                diag[g] = {"rows": int(m.sum()), "pos": int(yy.sum()), "auc": float(roc_auc_score(yy, pp)),
                           "mean_p_pos": float(pp[yy == 1].mean()), "share_pos_p_gt_0.5": float(hi[yy == 1].mean()),
                           "precision_p_gt_0.5": float(yy[hi].mean()) if hi.any() else None}
        res["diag_by_group"] = diag
        log(f"[{name}] diagnostics by S1 group: {json.dumps(diag)}")
        # claims of the S1 OUTSIDE the universe (test-time one-parent emulation for the consumer): calibrated
        # probability (isotonic on the training OOF), expected-F0.5 decode per S1 on rows with p >= 1e-3
        cal_all = iso.predict(oof_all)
        m = np.flatnonzero(~in_u & (oof_all >= 1e-3))
        r_dec = decode_arrays(s1r[m], cal_all[m], method="expected_f", n_jobs=a.workers)
        sel = m[r_dec.selected]
        take = pa.array(sel, pa.int64())
        claims = pa.table({"s1_id": _as_arrow(feats["s1_id"]).take(take), "cand_id": _as_arrow(feats["cand_id"]).take(take),
                           "p": pa.array(cal_all[sel].astype(np.float32)),
                           "excl": pa.array(excl_row[sel] if excl_row is not None else np.zeros(len(sel), dtype=bool)),
                           "ck": pa.array(ck_row[sel].astype(str))})
        pq.write_table(claims, os.path.join(a.out_dir, f"claims_{name}.parquet"), compression="zstd")
        res["claims_outside_universe"] = {"rows_decoded": int(len(m)), "claims": int(len(sel)),
                                          "claim_precision": float(y[sel].mean()) if len(sel) else None}
        log(f"claims_{name}.parquet: {len(sel):,} selected pairs of S1 outside the universe "
            f"(true-pair share {res['claims_outside_universe']['claim_precision']})")
        del cal_all
        # vendor-side aggregates for the universe rows
        for tag, ex in (("all", None), ("noex", excl_row)):
            if tag == "noex" and ex is None:
                continue
            vs = vendor_side(keys, oof_all, in_u, ex, tag)
            vs.write_parquet(os.path.join(a.out_dir, f"vendor_{name}_{tag}.parquet"), compression="zstd")
            log(f"vendor_{name}_{tag}.parquet: {vs.height:,} universe rows")
        metrics["results"][name] = res
        with open(os.path.join(a.out_dir, "metrics.json"), "w") as fh:
            json.dump(metrics, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        del X
    t = time.time()
    pq.write_table(pa.table(out_cols), os.path.join(a.out_dir, "l1_all.parquet"), compression="zstd",
                   row_group_size=4_000_000)
    log(f"l1_all.parquet written ({time.time() - t:.0f}s, "
        f"{os.path.getsize(os.path.join(a.out_dir, 'l1_all.parquet')) / 1e9:.2f} GB)")
    metrics["total_s"] = round(time.time() - t_all, 1)
    with open(os.path.join(a.out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"done in {metrics['total_s']:.0f}s")


def main(argv=None) -> int:
    ap = build_parser()
    ap.add_argument("--configs", required=True, help="';'-separated NAME:HOLDOUT:DROP1,DROP2 (HOLDOUT may be empty)")
    ap.add_argument("--universe-check", default=None, help="OOF parquet whose S1 set must equal the universe")
    ap.add_argument("--ref-model-dir", default=None, help="reference model dir: feature-identity check + top features")
    ap.add_argument("--n-top-feats", type=int, default=20)
    run(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
