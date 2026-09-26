"""India rehearsal (unseen country) of the level-2 stack: level-1 = noise-strip A LOCO fusion (train US only, India = mean
of the 5 fold models), level-2 features = HF lane's src/stack.py groups (a S1 side, d source, c coherence, e empty flags,
bu in-universe vendor diag) + vendor side over ALL S1 from the US-only no-LLM level-1 (box stack_l1, b / bm / n).
Level 2 trained on US rows only (same folds, gate l1 >= 1e-3), India = mean of the fold models, nothing tuned on India.

  python in_stack.py feats  --out DIR
  python in_stack.py vendor --out DIR --vendor VENDOR_PARQUET
  python in_stack.py train  --out DIR --variants "LADE=base,a,d,e;..."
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
sys.path.insert(0, "/home/arush/amlc_ws/gates/noise/R/code")  # the Q_India code snapshot (src.decode / train_matcher)
sys.path.insert(0, os.path.join(HERE, "boxcode"))
import harness  # noqa: E402
import stack as S  # noqa: E402

T0 = time.time()
L1 = "/home/arush/amlc_ws/gates/noise/R/exp26/noise/out_A/oof.parquet"
NORM = "/home/arush/amlc_ws/gates/noise/R/norm"
NOLLM = "/home/arush/amlc_ws/box/exp26/q35/loco_dense_India_oof.parquet"


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def feats(a):
    from sklearn.isotonic import IsotonicRegression
    os.makedirs(a.out, exist_ok=True)
    D = pl.read_parquet(a.l1, columns=["s1_id", "cand_id", "label", "raw", "fold"]).rename({"raw": "l1"})
    D = D.with_columns(pl.col("cand_id").str.starts_with("S2-").cast(pl.Float32).alias("is_s2"))
    U = D.filter(pl.col("fold") >= 0)
    F = D.filter(pl.col("fold") == -1)
    y = U["label"].to_numpy().astype(np.int8)
    l1 = U["l1"].to_numpy().astype(np.float64)
    p1 = S.per_fold_calibration(l1, y, U["fold"].to_numpy(), np.ones(len(U), dtype=bool), 5)
    U = U.with_columns(pl.Series("p1", p1), pl.Series("l1_logit", S._logit(l1).astype(np.float32)))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(l1, y)
    fl1 = F["l1"].to_numpy().astype(np.float64)
    F = F.with_columns(pl.Series("p1", iso.predict(fl1)), pl.Series("l1_logit", S._logit(fl1).astype(np.float32)))
    U = S.s1_side(U, a.workers)
    F = S.s1_side(F, a.workers)
    log(f"U {U.height:,} / F {F.height:,} rows: S1 side done")
    ns = argparse.Namespace(norm_dir=NORM, pool_tables="s2,s3", workers=a.workers)
    out = []
    for T in (U, F):
        gate = T["l1"].to_numpy() >= 1e-3
        C = S.coherence(ns, T, gate)
        out.append(T.with_columns([pl.Series(f, C[:, j]) for j, f in enumerate(S.COH_FEATURES + S.E_FEATURES)]))
    U, F = out
    U.write_parquet(os.path.join(a.out, "U_feats.parquet"))
    F.write_parquet(os.path.join(a.out, "F_feats.parquet"))
    log("feats written")


def vendor(a):
    U = pl.read_parquet(os.path.join(a.out, "U_feats.parquet"))
    F = pl.read_parquet(os.path.join(a.out, "F_feats.parquet"))
    v = pl.read_parquet(a.vendor)
    v = v.select("s1_id", "cand_id", *[c for c in v.columns if c.startswith("vs_all_")])
    v = v.with_columns((pl.col("vs_all_own") / (pl.col("vs_all_own") + pl.col("vs_all_sum_other") + 1e-6))
                       .cast(pl.Float32).alias("vs_all_share"))
    res = []
    for T in (U, F):
        T = T.drop([c for c in T.columns if c.startswith("vs_all_")])
        n0 = T.height
        T = T.join(v, on=["s1_id", "cand_id"], how="left")
        assert T.height == n0
        log(f"vendor join: {T['vs_all_own'].null_count():,} of {n0:,} rows without vendor features")
        res.append(T)
    res[0].write_parquet(os.path.join(a.out, "U_feats.parquet"))
    res[1].write_parquet(os.path.join(a.out, "F_feats.parquet"))


def train(a):
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression
    U = pl.read_parquet(os.path.join(a.out, "U_feats.parquet"))
    F = pl.read_parquet(os.path.join(a.out, "F_feats.parquet"))
    y = U["label"].to_numpy().astype(np.int8)
    fold = U["fold"].to_numpy()
    l1 = U["l1"].to_numpy()
    gidx = np.flatnonzero(l1 >= 1e-3)
    fidx = np.flatnonzero(F["l1"].to_numpy() >= 1e-3)
    iso1 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(l1, y)
    cal1 = iso1.predict(l1)
    fcal1 = iso1.predict(F["l1"].to_numpy())
    evU = harness.Evaluator(U.select("s1_id", "cand_id", "label"), n_jobs=a.workers)
    evF = harness.Evaluator(F.select("s1_id", "cand_id", "label"), n_jobs=a.workers)
    h = pl.read_parquet(NOLLM, columns=["s1_id", "cand_id", "cal"]).rename({"cal": "cal_h"})
    hF = F.select("s1_id", "cand_id").join(h, on=["s1_id", "cand_id"], how="left")["cal_h"].to_numpy()
    hU = U.select("s1_id", "cand_id").join(h, on=["s1_id", "cand_id"], how="left")["cal_h"].to_numpy()
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))  # noqa: E731
    hedge = lambda p, hh: 1 / (1 + np.exp(-(0.8 * lg(p) + 0.2 * lg(hh))))  # noqa: E731

    def evalF(p):
        f, sel, sc, ef = evF.f05(p)
        st = evF.stats(sel)
        from l2_stack import s1_means
        st.update(s1_means(evF, sel))
        return f, sc, st

    fb, scb, stb = evalF(fcal1)
    fbh, scbh, stbh = evalF(hedge(fcal1, hF))
    fu, _, _, _ = evU.f05(cal1)
    log(f"L1: India {fb:.5f} {stb} | +hedge {fbh:.5f} | US OOF {fu:.5f}")
    res = {"L1": {"india": round(fb, 5), "india_hedge": round(fbh, 5), "us_oof": round(fu, 5), "stats": stb}}
    s1codes = U["s1_id"].cast(pl.Categorical).to_physical().to_numpy()[gidx]
    _, inv = np.unique(s1codes, return_inverse=True)
    inner = (np.random.default_rng(1).random(inv.max() + 1) < 0.1)[inv]
    g_fold, g_y = fold[gidx], y[gidx]
    cols = U.columns

    def boot(d):
        rng = np.random.default_rng(0)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(300)])
        return [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)]

    keep = {}
    for spec in [v for v in a.variants.split(";") if v.strip()]:
        name, grp = spec.split("=")
        fc = S.group_cols([g.strip() for g in grp.split(",")], cols)
        t = time.time()
        X = U.select(fc)[gidx].to_numpy().astype(np.float32)
        XF = F.select(fc)[fidx].to_numpy().astype(np.float32)
        params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255, num_threads=a.workers,
                      verbose=-1, seed=a.seed, metric="binary_logloss")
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
        iso2 = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof, g_y)
        final = cal1.copy()
        final[gidx] = iso2.predict(oof)
        ffinal = fcal1.copy()
        ffinal[fidx] = iso2.predict(mf)
        fu2, _, _, _ = evU.f05(final)
        f2, sc2, st2 = evalF(ffinal)
        f2h, sc2h, _ = evalF(hedge(ffinal, hF))
        imp = np.mean(imps, axis=0)
        imp = 100 * imp / imp.sum()
        top = sorted(zip(fc, imp), key=lambda x: -x[1])[:8]
        res[name] = {"groups": grp, "india": round(f2, 5), "delta": round(f2 - fb, 5), "ci95": boot(sc2 - scb),
                     "india_hedge": round(f2h, 5), "delta_hedge": round(f2h - fbh, 5), "ci95_hedge": boot(sc2h - scbh),
                     "us_oof": round(fu2, 5), "stats": st2, "top": [(f, round(float(v), 2)) for f, v in top]}
        log(f"RESULT {name} [{grp}]: India {f2:.5f} ({f2 - fb:+.5f}, CI {res[name]['ci95']}) prec/rec "
            f"{st2['mean_prec']}/{st2['mean_rec']} | +hedge {f2h:.5f} ({f2h - fbh:+.5f}, CI {res[name]['ci95_hedge']}) | "
            f"US OOF {fu2:.5f} ({fu2 - fu:+.5f}) | top {res[name]['top'][:5]} [{time.time() - t:.0f}s]")
        keep[name] = ffinal
        json.dump(res, open(os.path.join(a.out, f"results_seed{a.seed}.json"), "w"), indent=1, default=str)
    out = F.select("s1_id", "cand_id", "label", pl.col("p1").alias("cal_l1"))
    for name, p in keep.items():
        out = out.with_columns(pl.Series(f"cal_{name}", p.astype(np.float32)))
    out.write_parquet(os.path.join(a.out, f"india_l2_probs_seed{a.seed}.parquet"))
    log("done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["feats", "vendor", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--l1", default=L1)
    ap.add_argument("--vendor", default=None)
    ap.add_argument("--variants", default="LADE=base,a,d,e;LADEC=base,a,d,e,c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"feats": feats, "vendor": vendor, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
