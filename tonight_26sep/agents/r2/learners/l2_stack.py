"""Level-2 stacking over out-of-fold level-1 probabilities with S1-side (and optionally vendor-side) context features.

Input = an oof.parquet written by src/train_matcher.py / mech_run.py (s1_id, cand_id, label, raw, cal, fold; fold -1 =
held-out country scored by the average of the 5 fold models). Level-2 is trained on the fold >= 0 rows with the SAME
S1-level folds (GroupKFold by S1), early-stopped on a 10% inner slice of the training S1 ids, isotonic-calibrated on its
own OOF, then: OOF for fold >= 0 rows, 5-model average for fold -1 rows (and for --apply rows, e.g. France test).
Evaluation = harness.py (verbatim port of src/decode.py exact expected-F0.5 decoder + one-parent), macro F0.5 over all
universe S1 of the part (gt file). Nothing is fitted on fold -1 rows.

  python l2_stack.py --oof OOF --name NAME [--ctx s1|s1v] [--pass-feats FEATHER] [--hedge NOLLM_OOF]
                     [--apply PAIR_PROBS --apply-hedge NOLLM_PAIR_PROBS]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402

T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def lg(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


S1_CTX = ["l1", "s_n", "s_rank", "s_sum_other", "s_max_other", "s_n20_other", "s_n50_other", "s_n90_other",
          "s_gap_up", "s_gap_down", "s_sum_other_same", "s_n50_other_same", "s_rank_same", "is_s2"]
V_CTX = ["v_n", "v_rank", "v_max_other", "v_sum_other", "v_margin"]


def context(d: pl.DataFrame, pcol: str = "raw", vendor: bool = False) -> pl.DataFrame:
    """Context features of probability column pcol within the S1 group (and the vendor group if vendor=True)."""
    p = pl.col(pcol).cast(pl.Float64)
    d = d.with_columns(pl.col("cand_id").str.starts_with("S2-").cast(pl.Int8).alias("is_s2"))
    d = d.with_columns(
        p.clip(1e-7, 1 - 1e-7).log().sub((1 - p.clip(1e-7, 1 - 1e-7)).log()).cast(pl.Float32).alias("l1"),
        pl.len().over("s1_id").cast(pl.Float32).alias("s_n"),
        (p.sum().over("s1_id") - p).cast(pl.Float32).alias("s_sum_other"),
        ((p > 0.2).sum().over("s1_id") - (p > 0.2).cast(pl.Int64)).cast(pl.Float32).alias("s_n20_other"),
        ((p > 0.5).sum().over("s1_id") - (p > 0.5).cast(pl.Int64)).cast(pl.Float32).alias("s_n50_other"),
        ((p > 0.9).sum().over("s1_id") - (p > 0.9).cast(pl.Int64)).cast(pl.Float32).alias("s_n90_other"),
        (p.sum().over(["s1_id", "is_s2"]) - p).cast(pl.Float32).alias("s_sum_other_same"),
        ((p > 0.5).sum().over(["s1_id", "is_s2"]) - (p > 0.5).cast(pl.Int64)).cast(pl.Float32).alias("s_n50_other_same"),
        p.rank("ordinal", descending=True).over(["s1_id", "is_s2"]).cast(pl.Float32).alias("s_rank_same"),
    )
    # max of the others and neighbours in the S1's sorted list
    d = d.sort(["s1_id", pcol], descending=[False, True])
    d = d.with_columns(
        (pl.int_range(pl.len()).over("s1_id") + 1).cast(pl.Float32).alias("s_rank"),
        p.shift(1).over("s1_id").alias("_prev"),
        p.shift(-1).over("s1_id").alias("_next"),
        p.max().over("s1_id").alias("_top1"),
    )
    d = d.with_columns(
        pl.when(pl.col("s_rank") == 1).then(pl.col("_next").fill_null(0.0)).otherwise(pl.col("_top1"))
        .cast(pl.Float32).alias("s_max_other"),
        (pl.col("_prev") - p).fill_null(0.0).cast(pl.Float32).alias("s_gap_up"),
        (p - pl.col("_next")).fill_null(p).cast(pl.Float32).alias("s_gap_down"),
    ).drop("_prev", "_next", "_top1")
    if vendor:
        d = d.sort(["cand_id", pcol], descending=[False, True])
        d = d.with_columns(
            pl.len().over("cand_id").cast(pl.Float32).alias("v_n"),
            (pl.int_range(pl.len()).over("cand_id") + 1).cast(pl.Float32).alias("v_rank"),
            (p.sum().over("cand_id") - p).cast(pl.Float32).alias("v_sum_other"),
            p.shift(-1).over("cand_id").alias("_vnext"),
            p.max().over("cand_id").alias("_vtop"),
        )
        d = d.with_columns(
            pl.when(pl.col("v_rank") == 1).then(pl.col("_vnext").fill_null(0.0)).otherwise(pl.col("_vtop"))
            .cast(pl.Float32).alias("v_max_other"),
        ).with_columns((p - pl.col("v_max_other")).cast(pl.Float32).alias("v_margin")).drop("_vnext", "_vtop")
    return d


def s1_means(ev, sel):
    k = np.bincount(ev.s1_codes, weights=sel.astype(np.float64), minlength=ev.E)
    tp = np.bincount(ev.s1_codes, weights=(sel & (ev.y == 1)).astype(np.float64), minlength=ev.E)
    n = ev.n_true.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(k > 0, tp / k, np.nan)
        rec = np.where(n > 0, tp / n, np.nan)
    return {"mean_prec": round(float(np.nanmean(prec)), 5), "mean_rec": round(float(np.nanmean(rec)), 5),
            "empty_pred_share": round(float((k == 0).mean()), 5)}


def lgb_params(threads, seed=0, leaves=63):
    return dict(objective="binary", learning_rate=0.05, num_leaves=leaves, min_data_in_leaf=500, feature_fraction=0.9,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255, num_threads=threads, verbose=-1,
                seed=seed, metric="binary_logloss")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ctx", default="s1", choices=["s1", "s1v", "none"])
    ap.add_argument("--pass-feats", default=None, help="feather with level-1 features to pass through (joined on s1_id,cand_id)")
    ap.add_argument("--pass-cols", default=None, help="comma list of passthrough columns (default: all numeric)")
    ap.add_argument("--hedge", default=None, help="no-LLM member oof (same rows) for the 0.8/0.2 logit hedge check")
    ap.add_argument("--hedge-w", type=float, default=0.2)
    ap.add_argument("--apply", default=None, help="pair_probs parquet (s1_id, cand_id, raw, cal) to score with level-2")
    ap.add_argument("--apply-hedge", default=None, help="no-LLM pair_probs for the applied rows")
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--mono", type=int, default=1, help="monotone +1 constraint on l1")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    out = a.out or os.path.join(HERE, "runs", a.name)
    os.makedirs(out, exist_ok=True)
    d = pl.read_parquet(a.oof, columns=["s1_id", "cand_id", "label", "raw", "cal", "fold"])
    log(f"level-1 {a.oof}: {d.height:,} rows, folds {sorted(d['fold'].unique().to_list())}")
    if a.hedge:
        h = pl.read_parquet(a.hedge, columns=["s1_id", "cand_id", "cal", "label", "fold"]).rename(
            {"cal": "cal_h", "label": "_lh", "fold": "_fh"})
        d = d.join(h, on=["s1_id", "cand_id"], how="left")
        bad = d.filter(pl.col("cal_h").is_null() | (pl.col("_lh") != pl.col("label")) | (pl.col("_fh") != pl.col("fold"))).height
        assert bad == 0, f"hedge member misaligned: {bad}"
        d = d.drop("_lh", "_fh")
    vend = a.ctx == "s1v"
    feats = (S1_CTX + (V_CTX if vend else [])) if a.ctx != "none" else ["l1"]
    d = context(d, "raw", vendor=vend) if a.ctx != "none" else d.with_columns(pl.col("raw").map_batches(
        lambda s: pl.Series(lg(s.to_numpy())).cast(pl.Float32)).alias("l1"))
    if a.pass_feats:
        import pyarrow.feather as pf
        tab = pf.read_table(a.pass_feats)
        cols = [c for c in tab.schema.names if c not in ("s1_id", "cand_id", "s1_row", "pool_row", "country")]
        if a.pass_cols:
            cols = [c for c in a.pass_cols.split(",") if c]
        pfe = pl.from_arrow(tab.select(["s1_id", "cand_id"] + cols))
        del tab
        pfe = pfe.rename({c: f"f_{c}" for c in cols})
        d = d.join(pfe, on=["s1_id", "cand_id"], how="left")
        del pfe
        feats = feats + [f"f_{c}" for c in cols]
    d = d.sort(["s1_id", "cand_id"])
    log(f"context built: {len(feats)} level-2 features ({time.time() - T0:.0f}s)")

    y = d["label"].to_numpy().astype(np.float32)
    fold = d["fold"].to_numpy()
    X = d.select(feats).to_numpy().astype(np.float32)
    s1 = d["s1_id"].to_numpy()
    _, s1_code = np.unique(s1, return_inverse=True)
    inner = (np.random.default_rng(1).random(s1_code.max() + 1) < 0.1)[s1_code]
    is_tr = fold >= 0
    is_ho = fold == -1
    oof2 = np.full(len(d), np.nan)
    ho2 = np.zeros(len(d))
    mono = [1 if (f == "l1" and a.mono) else 0 for f in feats]
    boosters, iters = [], []
    K = int(fold[is_tr].max()) + 1
    for k in range(K):
        te = np.flatnonzero(is_tr & (fold == k))
        tra = np.flatnonzero(is_tr & (fold != k))
        va, tr = tra[inner[tra]], tra[~inner[tra]]
        prm = lgb_params(a.threads, seed=k, leaves=a.leaves)
        prm["monotone_constraints"] = mono
        dtr = lgb.Dataset(X[tr], label=y[tr], feature_name=feats, free_raw_data=True)
        dva = lgb.Dataset(X[va], label=y[va], reference=dtr)
        b = lgb.train(prm, dtr, num_boost_round=4000, valid_sets=[dva],
                      valid_names=["val"], callbacks=[lgb.early_stopping(100, verbose=False)])
        iters.append(b.best_iteration)
        oof2[te] = b.predict(X[te], num_iteration=b.best_iteration)
        if is_ho.any():
            ho2[is_ho] += b.predict(X[is_ho], num_iteration=b.best_iteration) / K
        b.save_model(os.path.join(out, f"l2_fold{k}.txt"), num_iteration=b.best_iteration)
        boosters.append(b)
        log(f"fold {k}: fit {len(tr):,} rows, best_iter {b.best_iteration}, val logloss {b.best_score['val']['binary_logloss']:.5f}")
    raw2 = np.where(is_tr, oof2, ho2)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof2[is_tr], y[is_tr])
    cal2 = iso.predict(raw2)
    import pickle
    with open(os.path.join(out, "l2_calibrator.pkl"), "wb") as fh:
        pickle.dump(iso, fh)
    json.dump({"features": feats, "mono": mono, "iters": iters, "leaves": a.leaves}, open(os.path.join(out, "l2_meta.json"), "w"))
    imp = np.mean([bb.feature_importance("gain") for bb in boosters], axis=0)
    imp = 100 * imp / imp.sum()
    order = np.argsort(-imp)
    log("importance: " + ", ".join(f"{feats[i]} {imp[i]:.2f}%" for i in order[:25]))
    d = d.with_columns(pl.Series("raw2", raw2.astype(np.float32)), pl.Series("cal2", cal2.astype(np.float32)))
    d.select("s1_id", "cand_id", "label", "raw", "cal", "raw2", "cal2", "fold",
             *(["cal_h"] if a.hedge else [])).write_parquet(os.path.join(out, "l2_oof.parquet"))

    # ---- evaluation
    res = {"name": a.name, "oof": a.oof, "ctx": a.ctx, "pass": a.pass_feats, "iters": iters, "parts": {}}
    for part, msk in (("heldout", is_ho), ("source_oof", is_tr)):
        if not msk.any():
            continue
        sub = d.filter(pl.Series(msk))
        ev = harness.Evaluator(sub, n_jobs=a.jobs)
        r = {}
        for lab, p in (("L1", sub["cal"].to_numpy()), ("L2", sub["cal2"].to_numpy())):
            f, sel, fs, ef = ev.f05(p)
            st = ev.stats(sel)
            st.update(s1_means(ev, sel))
            r[lab] = {"f05": round(f, 5), "expected": round(float(ef.mean()), 5), **st}
            log(f"[{part}] {lab}: F0.5 {f:.5f} (decoder expected {ef.mean():.5f}) {st}")
        if a.hedge:
            zh = lg(sub["cal_h"].to_numpy())
            w = a.hedge_w
            for lab, p in (("L1+hedge", sub["cal"].to_numpy()), ("L2+hedge", sub["cal2"].to_numpy())):
                pb = 1 / (1 + np.exp(-((1 - w) * lg(p) + w * zh)))
                f, sel, fs, ef = ev.f05(pb)
                st = ev.stats(sel)
                st.update(s1_means(ev, sel))
                r[lab] = {"f05": round(f, 5), "expected": round(float(ef.mean()), 5), **st}
                log(f"[{part}] {lab} (w={w}): F0.5 {f:.5f} (decoder expected {ef.mean():.5f}) {st}")
        from sklearn.metrics import roc_auc_score
        yy = sub["label"].to_numpy()
        r["auc_L1"] = float(roc_auc_score(yy, sub["cal"].to_numpy()))
        r["auc_L2"] = float(roc_auc_score(yy, sub["cal2"].to_numpy()))
        res["parts"][part] = r
        log(f"[{part}] pair AUC L1 {r['auc_L1']:.6f} L2 {r['auc_L2']:.6f}")
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)

    # ---- apply to an unseen set (France test pair_probs)
    if a.apply:
        t = pl.read_parquet(a.apply, columns=["s1_id", "cand_id", "raw", "cal"])
        if a.apply_hedge:
            th = pl.read_parquet(a.apply_hedge, columns=["s1_id", "cand_id", "cal"]).rename({"cal": "cal_h"})
            t = t.join(th, on=["s1_id", "cand_id"], how="left")
            assert t["cal_h"].null_count() == 0
        t = context(t, "raw", vendor=vend) if a.ctx != "none" else t.with_columns(pl.col("raw").map_batches(
            lambda s: pl.Series(lg(s.to_numpy())).cast(pl.Float32)).alias("l1"))
        assert not a.pass_feats, "apply with passthrough features not supported"
        t = t.sort(["s1_id", "cand_id"])
        Xt = t.select(feats).to_numpy().astype(np.float32)
        r2 = np.mean([b.predict(Xt, num_iteration=b.best_iteration) for b in boosters], axis=0)
        c2 = iso.predict(r2)
        t = t.with_columns(pl.Series("raw2", r2.astype(np.float32)), pl.Series("cal2", c2.astype(np.float32)))
        codes, uni = harness.factorize(t["s1_id"].to_numpy())
        cc, _ = harness.factorize(t["cand_id"].to_numpy())
        outs = {}
        for lab, p in (("L1", t["cal"].to_numpy()), ("L2", c2)) + (
                (("L1+hedge", 1 / (1 + np.exp(-((1 - a.hedge_w) * lg(t["cal"].to_numpy()) + a.hedge_w * lg(t["cal_h"].to_numpy()))))),
                 ("L2+hedge", 1 / (1 + np.exp(-((1 - a.hedge_w) * lg(c2) + a.hedge_w * lg(t["cal_h"].to_numpy())))))) if a.apply_hedge else ()):
            p = np.clip(np.nan_to_num(np.asarray(p, dtype=np.float64)), 0, 1)
            sel, kk, ef = harness.decode_expected_f(codes, p, len(uni), n_jobs=a.jobs)
            sel = harness.one_parent_mask(sel, cc, p)
            n_s1 = len(uni)
            per = np.bincount(codes, weights=sel.astype(float), minlength=n_s1)
            hist = np.bincount(np.minimum(per.astype(int), 7), minlength=8) / n_s1
            outs[lab] = {"pairs": int(sel.sum()), "per_s1": round(float(sel.sum()) / n_s1, 4),
                         "empty_share": round(float((per == 0).mean()), 4), "expected_f05": round(float(ef.mean()), 5),
                         "k_hist_0to7+": [round(float(x), 4) for x in hist]}
            log(f"[apply] {lab}: {outs[lab]}")
            t = t.with_columns(pl.Series(f"sel_{lab.replace('+', '_')}", sel))
        t.write_parquet(os.path.join(out, "apply_pair_probs_l2.parquet"))
        res["apply"] = outs
        json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
