"""Level-1 learner variants on the India rehearsal (train US only, score India) with the exact Q_India feature table.

Feature table = box/exp26/cotrain/feats_q35.feather (the 0.96755 Q_India run's features, 10.8M rows); with --scores the
cross-encoder columns (sim_ce, sim_ce_rank, sim_ce_gap) are recomputed from that score file exactly like
scripts/ce_merge.py (noise-strip A = gates/noise/R/exp26/noise/scores_A.parquet). Labels + folds come from the reference
LOCO oof.parquet (same universe / folds). Train on US rows (5 folds, early stopping on a 10% inner slice of the training
S1 ids, train_matcher's LightGBM params unless overridden), isotonic on US OOF, India = average of the 5 fold models.
Evaluation = harness.py (exact expected-F0.5 decoder + one-parent) on India and US OOF, also with the 0.8/0.2 hedge.

  python l1_variants.py --name NAME [--scores S.parquet] [--ic] [--mono] [--ff 0.8] [--leaves 127] [--drop a,b]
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
from l2_stack import lg, s1_means  # noqa: E402

T0 = time.time()
FEATHER = "/home/arush/amlc_ws/box/exp26/cotrain/feats_q35.feather"
REF_OOF = "/home/arush/amlc_ws/gates/noise/R/exp26/noise/out_A/oof.parquet"
NOLLM = "/home/arush/amlc_ws/box/exp26/q35/loco_dense_India_oof.parquet"
LLM_COLS = ["sim_ce", "sim_ce_rank", "sim_ce_gap"]


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def load_table(scores: str | None, extra: str | None = None) -> pl.DataFrame:
    import pyarrow.feather as pf
    d = pl.from_arrow(pf.read_table(FEATHER))
    if scores:
        sc = pl.read_parquet(scores).unique(["s1_id", "cand_id"])
        sc = sc.with_columns((1 / (1 + (-pl.col("ce_logit")).exp())).cast(pl.Float32).alias("sim_ce")).drop("ce_logit")
        sc = sc.with_columns(pl.col("sim_ce").rank("ordinal", descending=True).over("s1_id").cast(pl.Float32).alias("sim_ce_rank"),
                             (pl.col("sim_ce").max().over("s1_id") - pl.col("sim_ce")).cast(pl.Float32).alias("sim_ce_gap"))
        d = d.drop(LLM_COLS).join(sc, on=["s1_id", "cand_id"], how="left").with_columns(
            [pl.col(c).fill_null(-1.0) for c in LLM_COLS])
    ref = pl.read_parquet(REF_OOF, columns=["s1_id", "cand_id", "label", "fold"])
    d = d.join(ref, on=["s1_id", "cand_id"], how="inner")
    if extra:
        ex = pl.read_parquet(extra)
        d = d.join(ex, on=["s1_id", "cand_id"], how="left")
    return d.sort(["s1_id", "cand_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--scores", default="/home/arush/amlc_ws/gates/noise/R/exp26/noise/scores_A.parquet")
    ap.add_argument("--extra", default=None, help="parquet (s1_id, cand_id, extra feature columns) to add")
    ap.add_argument("--ic", default="", help="interaction constraints: 'llm' = [LLM cols] vs [rest]")
    ap.add_argument("--mono", action="store_true", help="monotone +1 on sim_ce")
    ap.add_argument("--ff", type=float, default=0.8)
    ap.add_argument("--leaves", type=int, default=127)
    ap.add_argument("--mdl", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--drop", default="")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--save-oof", action="store_true")
    ap.add_argument("--learner", default="lgb", choices=["lgb", "xgb", "cat"])
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    import lightgbm as lgb
    from sklearn.isotonic import IsotonicRegression

    out = os.path.join(HERE, "runs", "l1_" + a.name)
    os.makedirs(out, exist_ok=True)
    d = load_table(a.scores, a.extra)
    drop = set(filter(None, a.drop.split(","))) | {"s1_id", "cand_id", "s1_row", "pool_row", "label", "fold", "country"}
    feats = [c for c in d.columns if c not in drop]
    log(f"table {d.height:,} rows, {len(feats)} features; scores={a.scores}")
    y = d["label"].to_numpy().astype(np.float32)
    fold = d["fold"].to_numpy()
    X = d.select(feats).to_numpy().astype(np.float32)
    _, s1_code = np.unique(d["s1_id"].to_numpy(), return_inverse=True)
    inner = (np.random.default_rng(1).random(s1_code.max() + 1) < 0.1)[s1_code]
    is_tr, is_ho = fold >= 0, fold == -1
    prm = dict(objective="binary", learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.mdl, feature_fraction=a.ff,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255, num_threads=a.threads, verbose=-1,
               metric="binary_logloss")
    if a.ic == "llm":
        g1 = [i for i, f in enumerate(feats) if f in LLM_COLS]
        g2 = [i for i, f in enumerate(feats) if f not in LLM_COLS]
        prm["interaction_constraints"] = [g1, g2]
    if a.mono:
        prm["monotone_constraints"] = [1 if f == "sim_ce" else 0 for f in feats]
    oof = np.full(len(d), np.nan)
    ho = np.zeros(len(d))
    boosters = []
    for k in range(5):
        te = np.flatnonzero(is_tr & (fold == k))
        tra = np.flatnonzero(is_tr & (fold != k))
        va, tr = tra[inner[tra]], tra[~inner[tra]]
        prm["seed"] = k
        if a.learner == "lgb":
            dtr = lgb.Dataset(X[tr], label=y[tr], feature_name=feats, free_raw_data=True)
            dva = lgb.Dataset(X[va], label=y[va], reference=dtr)
            b = lgb.train(prm, dtr, num_boost_round=3000, valid_sets=[dva], valid_names=["val"],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            oof[te] = b.predict(X[te], num_iteration=b.best_iteration)
            ho[is_ho] += b.predict(X[is_ho], num_iteration=b.best_iteration) / 5
            boosters.append(b)
            log(f"fold {k}: fit {len(tr):,}, best_iter {b.best_iteration}, val logloss {b.best_score['val']['binary_logloss']:.5f}")
        elif a.learner == "xgb":
            import xgboost as xgb
            dtr = xgb.QuantileDMatrix(X[tr], label=y[tr], max_bin=255, feature_names=feats)
            dva = xgb.DMatrix(X[va], label=y[va], feature_names=feats)
            xp = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device=a.device,
                      grow_policy="lossguide", max_leaves=a.leaves, max_depth=0, eta=a.lr, min_child_weight=1.0,
                      subsample=0.8, colsample_bytree=a.ff, reg_lambda=1.0, max_bin=255, nthread=a.threads, seed=k)
            b = xgb.train(xp, dtr, num_boost_round=3000, evals=[(dva, "val")], early_stopping_rounds=100, verbose_eval=False)
            it = (0, b.best_iteration + 1)
            oof[te] = b.predict(xgb.DMatrix(X[te], feature_names=feats), iteration_range=it)
            ho[is_ho] += b.predict(xgb.DMatrix(X[is_ho], feature_names=feats), iteration_range=it) / 5
            log(f"fold {k}: [xgb] fit {len(tr):,}, best_iter {b.best_iteration + 1}, val logloss {b.best_score:.5f}")
        else:
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(iterations=3000, learning_rate=max(a.lr, 0.08), depth=8, loss_function="Logloss",
                                   border_count=254, thread_count=a.threads, random_seed=k, od_type="Iter", od_wait=100,
                                   task_type="GPU" if a.device.startswith("cuda") else "CPU", verbose=0)
            m.fit(X[tr], y[tr], eval_set=(X[va], y[va]), use_best_model=True)
            oof[te] = m.predict_proba(X[te])[:, 1]
            ho[is_ho] += m.predict_proba(X[is_ho])[:, 1] / 5
            log(f"fold {k}: [cat] fit {len(tr):,}, best_iter {m.get_best_iteration()}")
    raw = np.where(is_tr, oof, ho)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof[is_tr], y[is_tr])
    cal = iso.predict(raw)
    if boosters:
        imp = np.mean([bb.feature_importance("gain") for bb in boosters], axis=0)
        imp = 100 * imp / imp.sum()
        order = np.argsort(-imp)
        log("importance: " + ", ".join(f"{feats[i]} {imp[i]:.2f}%" for i in order[:20]))
    res = {"name": a.name, "args": vars(a), "iters": [b.best_iteration for b in boosters], "parts": {}}
    o = d.select("s1_id", "cand_id", "label", "fold").with_columns(pl.Series("raw", raw.astype(np.float32)),
                                                                     pl.Series("cal", cal.astype(np.float32)))
    h = pl.read_parquet(NOLLM, columns=["s1_id", "cand_id", "cal"]).rename({"cal": "cal_h"})
    o = o.join(h, on=["s1_id", "cand_id"], how="left")
    if a.save_oof:
        o.write_parquet(os.path.join(out, "oof.parquet"))
    for part, flt in (("heldout", pl.col("fold") == -1), ("source_oof", pl.col("fold") >= 0)):
        sub = o.filter(flt)
        ev = harness.Evaluator(sub, n_jobs=a.jobs)
        r = {}
        pc = sub["cal"].to_numpy()
        for lab, p in (("L1", pc), ("L1+hedge", 1 / (1 + np.exp(-(0.8 * lg(pc) + 0.2 * lg(sub["cal_h"].to_numpy())))))):
            f, sel, _, ef = ev.f05(p)
            st = ev.stats(sel)
            st.update(s1_means(ev, sel))
            r[lab] = {"f05": round(f, 5), "expected": round(float(ef.mean()), 5), **st}
            log(f"[{part}] {lab}: F0.5 {f:.5f} (expected {ef.mean():.5f}) {st}")
        res["parts"][part] = r
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1, default=str)
    log("done")


if __name__ == "__main__":
    main()
