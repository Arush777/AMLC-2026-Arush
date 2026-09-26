"""France-route level-2 stack: features from the HF lane's src/stack.py (S1 side a, source d, coherence c, empty flags e;
copied to boxcode/) + vendor-side competition over ALL S1 from a no-CE/no-LLM level-1 ("noce", b / bm / n), trained on
the France-route US/IN universe (fv2 v2 OOF, same 300k S1 / folds), applied to France test pair probabilities.

  python fr_stack.py feats  --out DIR           (builds DIR/U_feats.parquet and DIR/F_feats.parquet)
  python fr_stack.py train  --out DIR --variants "LADE=base,a,d,e;..." [--apply-variant NAME]

Protocol = src/stack.py: p1 = per-fold isotonic of the level-1 OOF for universe rows (fit on the OTHER folds), and the
level-1 calibrator (isotonic on all OOF) for France rows; gate l1 >= 1e-3 (other rows keep the level-1 calibrated prob);
level-2 fold models on the same folds (10% inner early-stopping S1), isotonic on level-2 OOF; France = mean of fold models.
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
sys.path.insert(0, "/home/arush/amlc_ws/f2/code/repo")  # src.decode / src.features / src.train_matcher of the France route
sys.path.insert(0, os.path.join(HERE, "boxcode"))
import harness  # noqa: E402
import stack as S  # noqa: E402  (HF lane's src/stack.py, unchanged copy)

T0 = time.time()
V = "/home/arush/amlc_ws/fv2/runs"
NORM_TR = "/home/arush/amlc_ws/f2/norm_v2"


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def vendor_feats(keys: pl.DataFrame, p: np.ndarray, want: pl.DataFrame, tag="all") -> pl.DataFrame:
    """Vendor-side competition over ALL rows of ``keys`` (s1_id, cand_id) with probability p, for the rows in ``want``.
    Same definitions as stack_l1.vendor_side (+ share = own / (own + sum_other))."""
    df = keys.with_columns(pl.Series("p", p.astype(np.float32)))
    agg = (df.sort("p", descending=True).group_by("cand_id")
           .agg(pl.col("p").first().alias("_top1"), pl.col("s1_id").first().alias("_top1_s1"),
                pl.col("p").slice(1, 1).first().alias("_top2"), pl.col("p").sum().alias("_sum"),
                pl.len().alias("_n"), (pl.col("p") > 0.5).sum().alias("_n50")))
    u = want.select("s1_id", "cand_id").join(df, on=["s1_id", "cand_id"], how="left").join(agg, on="cand_id", how="left")
    best_other = pl.when(pl.col("_top1_s1") == pl.col("s1_id")).then(pl.col("_top2")).otherwise(pl.col("_top1"))
    u = u.with_columns(
        best_other.fill_null(0.0).alias(f"vs_{tag}_best_other"),
        (pl.col("_sum") - pl.col("p")).alias(f"vs_{tag}_sum_other"),
        (pl.col("_n") - 1).cast(pl.Float32).alias(f"vs_{tag}_n_other"),
        (pl.col("_n50") - (pl.col("p") > 0.5).cast(pl.UInt32)).cast(pl.Float32).alias(f"vs_{tag}_n50_other"),
    ).with_columns((pl.col("p") - pl.col(f"vs_{tag}_best_other")).alias(f"vs_{tag}_margin"),
                   pl.col("p").alias(f"vs_{tag}_own"))
    u = u.with_columns((pl.col(f"vs_{tag}_own") / (pl.col(f"vs_{tag}_own") + pl.col(f"vs_{tag}_sum_other") + 1e-6))
                       .cast(pl.Float32).alias(f"vs_{tag}_share"))
    return u.select("s1_id", "cand_id", *[c for c in u.columns if c.startswith(f"vs_{tag}_")])


def add_vendor(a):
    U = pl.read_parquet(os.path.join(a.out, "U_feats.parquet"))
    F = pl.read_parquet(os.path.join(a.out, "F_feats.parquet"))
    U = U.drop([c for c in U.columns if c.startswith("vs_all_")])
    F = F.drop([c for c in F.columns if c.startswith("vs_all_")])
    va = pl.read_parquet(a.vendor_all, columns=["s1_id", "cand_id", "raw"])
    oofn = pl.read_parquet(a.vendor_oof, columns=["s1_id", "cand_id", "raw"]).rename({"raw": "raw_oof"})
    va = va.join(oofn, on=["s1_id", "cand_id"], how="left").with_columns(
        pl.coalesce("raw_oof", "raw").alias("p")).drop("raw", "raw_oof")
    log(f"vendor table (train): {va.height:,} rows, {oofn.height:,} universe rows replaced by noce OOF")
    vu = vendor_feats(va.select("s1_id", "cand_id"), va["p"].to_numpy(), U)
    U = U.join(vu, on=["s1_id", "cand_id"], how="left")
    vf = pl.read_parquet(a.vendor_apply, columns=["s1_id", "cand_id", "raw"])
    vff = vendor_feats(vf.select("s1_id", "cand_id"), vf["raw"].to_numpy(), F)
    F = F.join(vff, on=["s1_id", "cand_id"], how="left")
    log(f"vendor features: U null {U['vs_all_own'].null_count():,}, F null {F['vs_all_own'].null_count():,}")
    U.write_parquet(os.path.join(a.out, "U_feats.parquet"))
    F.write_parquet(os.path.join(a.out, "F_feats.parquet"))
    log("vendor features joined")


def build(a):
    from sklearn.isotonic import IsotonicRegression
    os.makedirs(a.out, exist_ok=True)
    ns = argparse.Namespace(norm_dir=NORM_TR, pool_tables="s2,s3", workers=a.workers)
    # ---------------- universe (US/IN France-route OOF)
    U = pl.read_parquet(a.l1_oof, columns=["s1_id", "cand_id", "label", "raw", "cal", "fold"]).rename({"raw": "l1"})
    U = U.with_columns(pl.col("cand_id").str.starts_with("S2-").cast(pl.Float32).alias("is_s2"))
    y = U["label"].to_numpy().astype(np.int8)
    fold = U["fold"].to_numpy()
    l1 = U["l1"].to_numpy().astype(np.float64)
    p1 = S.per_fold_calibration(l1, y, fold, np.ones(len(U), dtype=bool), 5)
    U = U.with_columns(pl.Series("p1", p1), pl.Series("l1_logit", S._logit(l1).astype(np.float32)))
    U = S.s1_side(U, a.workers)
    log(f"U: {U.height:,} rows, S1 side done")
    # ---------------- France test rows of the same level-1
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(l1, y)
    F = pl.read_parquet(a.l1_apply, columns=["s1_id", "cand_id", "raw", "cal"]).rename({"raw": "l1"})
    fl1 = F["l1"].to_numpy().astype(np.float64)
    F = F.with_columns(pl.col("cand_id").str.starts_with("S2-").cast(pl.Float32).alias("is_s2"),
                       pl.Series("p1", iso.predict(fl1)), pl.Series("l1_logit", S._logit(fl1).astype(np.float32)),
                       pl.lit(0, dtype=pl.Int8).alias("label"), pl.lit(-1, dtype=pl.Int8).alias("fold"))
    d = float(np.abs(F["p1"].to_numpy() - F["cal"].to_numpy()).max())
    log(f"F: {F.height:,} rows; max |p1 - production cal| = {d:.2e}")
    F = S.s1_side(F, a.workers)
    # ---------------- coherence + empty flags (gated rows)
    if not a.no_coh:
        for name, T, nd in (("U", U, NORM_TR), ("F", F, a.norm_apply)):
            ns.norm_dir = nd
            gate = T["l1"].to_numpy() >= 1e-3
            C = S.coherence(ns, T, gate)
            T = T.with_columns([pl.Series(f, C[:, j]) for j, f in enumerate(S.COH_FEATURES + S.E_FEATURES)])
            if name == "U":
                U = T
            else:
                F = T
            log(f"{name}: coherence on {int(gate.sum()):,} gated rows")
    # ---------------- vendor side over ALL S1 (noce)
    if a.vendor_all:
        va = pl.read_parquet(a.vendor_all, columns=["s1_id", "cand_id", "raw"])
        oofn = pl.read_parquet(a.vendor_oof, columns=["s1_id", "cand_id", "raw"]).rename({"raw": "raw_oof"})
        va = va.join(oofn, on=["s1_id", "cand_id"], how="left").with_columns(
            pl.coalesce("raw_oof", "raw").alias("p")).drop("raw", "raw_oof")
        log(f"vendor table (train): {va.height:,} rows, {oofn.height:,} universe rows replaced by noce OOF")
        vu = vendor_feats(va.select("s1_id", "cand_id"), va["p"].to_numpy(), U)
        U = U.join(vu, on=["s1_id", "cand_id"], how="left")
        vf = pl.read_parquet(a.vendor_apply, columns=["s1_id", "cand_id", "raw"])
        vff = vendor_feats(vf.select("s1_id", "cand_id"), vf["raw"].to_numpy(), F)
        F = F.join(vff, on=["s1_id", "cand_id"], how="left")
        log(f"vendor features: U null {U['vs_all_own'].null_count():,}, F null {F['vs_all_own'].null_count():,}")
    U.write_parquet(os.path.join(a.out, "U_feats.parquet"))
    F.write_parquet(os.path.join(a.out, "F_feats.parquet"))
    log("feats written")


def train(a):
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression
    U = pl.read_parquet(os.path.join(a.out, "U_feats.parquet"))
    F = pl.read_parquet(os.path.join(a.out, "F_feats.parquet"))
    y = U["label"].to_numpy().astype(np.int8)
    fold = U["fold"].to_numpy()
    l1 = U["l1"].to_numpy()
    gate = l1 >= 1e-3
    fgate = F["l1"].to_numpy() >= 1e-3
    iso1 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(l1, y)
    cal1 = iso1.predict(l1)
    fcal1 = iso1.predict(F["l1"].to_numpy())
    ev = harness.Evaluator(U.select("s1_id", "cand_id", "label"), n_jobs=a.workers)
    f_base, sel_b, sc_b, _ = ev.f05(cal1)
    log(f"L1 baseline (universe CV): {f_base:.5f} {ev.stats(sel_b)}")
    res = {"L1": {"cv": round(f_base, 5)}}
    gidx = np.flatnonzero(gate)
    s1codes = U["s1_id"].cast(pl.Categorical).to_physical().to_numpy()[gidx]
    _, inv = np.unique(s1codes, return_inverse=True)
    inner = (np.random.default_rng(1).random(inv.max() + 1) < 0.1)[inv]
    g_fold, g_y = fold[gidx], y[gidx]
    fidx = np.flatnonzero(fgate)
    hedge = None
    if a.hedge_apply:
        h = pl.read_parquet(a.hedge_apply, columns=["s1_id", "cand_id", "cal"]).rename({"cal": "cal_h"})
        hedge = F.select("s1_id", "cand_id").join(h, on=["s1_id", "cand_id"], how="left")["cal_h"].to_numpy()
        assert not np.isnan(hedge).any()
    fcodes, funi = harness.factorize(F["s1_id"].to_numpy())
    fcc, _ = harness.factorize(F["cand_id"].to_numpy())

    def france_diag(p):
        p = np.clip(np.nan_to_num(np.asarray(p, dtype=np.float64)), 0, 1)
        sel, kk, ef = harness.decode_expected_f(fcodes, p, len(funi), n_jobs=a.workers)
        sel = harness.one_parent_mask(sel, fcc, p)
        per = np.bincount(fcodes, weights=sel.astype(float), minlength=len(funi))
        hist = np.bincount(np.minimum(per.astype(int), 7), minlength=8) / len(funi)
        return sel, {"pairs": int(sel.sum()), "per_s1": round(float(sel.sum()) / len(funi), 4),
                     "empty": round(float((per == 0).mean()), 4), "exp_f05": round(float(ef.mean()), 5),
                     "khist": [round(float(x), 4) for x in hist]}

    sel_f1, d1 = france_diag(fcal1)
    log(f"France L1: {d1}")
    res["L1"]["france"] = d1
    outs = {"L1": sel_f1}
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))  # noqa: E731
    if hedge is not None:
        ph = 1 / (1 + np.exp(-(0.8 * lg(fcal1) + 0.2 * lg(hedge))))
        s, dh = france_diag(ph)
        res["L1+hedge"] = {"france": dh}
        outs["L1+hedge"] = s
        log(f"France L1+hedge: {dh}")
    cols = U.columns
    save = {}
    for spec in [v for v in a.variants.split(";") if v.strip()]:
        name, grp = spec.split("=")
        fc = S.group_cols([g.strip() for g in grp.split(",")], cols)
        t = time.time()
        X = U.select(fc)[gidx].to_numpy().astype(np.float32)
        XF = F.select(fc)[fidx].to_numpy().astype(np.float32)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255, num_threads=a.workers,
                      verbose=-1, seed=0, metric="binary_logloss")
        oof = np.full(len(gidx), np.nan)
        mf = np.zeros(len(fidx))
        imps = []
        for k in range(5):
            tr_all = np.flatnonzero(g_fold != k)
            va, tr = tr_all[inner[tr_all]], tr_all[~inner[tr_all]]
            te = np.flatnonzero(g_fold == k)
            dtr = lgb.Dataset(X[tr], label=g_y[tr], feature_name=fc, free_raw_data=True)
            dva = lgb.Dataset(X[va], label=g_y[va], reference=dtr)
            b = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], valid_names=["val"],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            oof[te] = b.predict(X[te], num_iteration=b.best_iteration)
            mf += b.predict(XF, num_iteration=b.best_iteration) / 5
            imps.append(b.feature_importance("gain"))
            b.save_model(os.path.join(a.out, f"l2_{name}_fold{k}.txt"), num_iteration=b.best_iteration)
        iso2 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, g_y)
        final = cal1.copy()
        final[gidx] = iso2.predict(oof)
        f2, sel2, sc2, _ = ev.f05(final)
        d = sc2 - sc_b
        rng = np.random.default_rng(0)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(300)])
        ffinal = fcal1.copy()
        ffinal[fidx] = iso2.predict(mf)
        self_f, dF = france_diag(ffinal)
        imp = np.mean(imps, axis=0)
        imp = 100 * imp / imp.sum()
        top = sorted(zip(fc, imp), key=lambda x: -x[1])[:8]
        res[name] = {"groups": grp, "cv": round(f2, 5), "delta": round(float(d.mean()), 5),
                     "ci95": [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)],
                     "stats": ev.stats(sel2), "france": dF, "top": [(f, round(float(v), 2)) for f, v in top]}
        log(f"RESULT {name} [{grp}]: CV {f2:.5f} vs L1 {f_base:.5f} (delta {d.mean():+.5f}, CI {res[name]['ci95']}); "
            f"France {dF}; top {res[name]['top']} [{time.time() - t:.0f}s]")
        save[name] = (ffinal, self_f)
        if hedge is not None:
            ph = 1 / (1 + np.exp(-(0.8 * lg(ffinal) + 0.2 * lg(hedge))))
            s, dh = france_diag(ph)
            res[name]["france_hedge"] = dh
            save[name + "+hedge"] = (ph, s)
            log(f"   {name}+hedge France: {dh}")
        json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=str)
    # France probability / selection file for the requested variants
    out = F.select("s1_id", "cand_id", pl.col("l1").alias("raw_l1"), pl.col("p1").alias("cal_l1")).with_columns(
        pl.Series("sel_L1", sel_f1))
    for name, (p, s) in save.items():
        out = out.with_columns(pl.Series(f"cal_{name.replace('+', '_')}", p.astype(np.float32)),
                               pl.Series(f"sel_{name.replace('+', '_')}", s))
    out.write_parquet(os.path.join(a.out, "france_pair_probs_l2.parquet"))
    log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["feats", "vendor", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--l1-oof", default=f"{V}/v2/oof.parquet")
    ap.add_argument("--l1-apply", default=f"{V}/v2/fr_pred/pair_probs.parquet")
    ap.add_argument("--norm-apply", default=os.path.join(HERE, "norm_fr_test"))
    ap.add_argument("--vendor-all", default=None, help="noce pair_probs over ALL train rows (mean of fold models)")
    ap.add_argument("--vendor-oof", default=None, help="noce oof.parquet (universe rows)")
    ap.add_argument("--vendor-apply", default=None, help="noce France pair_probs")
    ap.add_argument("--hedge-apply", default=f"{V}/v2_nollm/fr_pred/pair_probs.parquet")
    ap.add_argument("--variants", default="LADE=base,a,d,e;LADEC=base,a,d,e,c")
    ap.add_argument("--no-coh", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"feats": build, "vendor": add_vendor, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
