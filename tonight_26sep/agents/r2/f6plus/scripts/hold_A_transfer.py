"""Arm A cross-country robustness: combiner trained only on one country's HOLD S1 pairs, evaluated on the other country (both halves),
hybrid decision at (0.65, 0.4)."""
import sys, glob; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, numpy as np, lightgbm as lgb, p2
import hold_A_final as H
W = H.W; E = H.E; Vx = H.Vx
XF = pl.read_parquet(f"{W}/hold_V_ce.parquet")
Q = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f"{W}/hold_llm_pr/part_*.parquet"))])
XF = H.qwen_feats(XF.join(Q, on=["qi", "di"], how="left")); zq = H.zone_of(XF)
X = H.p_feats(XF.join(Vx.select("qi", "di"), on=["qi", "di"])).join(p2._S1.select("di", "half", "country"), on="di", how="left")
X = X.join(zq.with_columns(pl.lit(1).alias("inzone")), on="qi", how="left").with_columns(pl.col("inzone").fill_null(0))
bad_pairs = H.LLMTR.select(pl.col("s1_id").alias("entity_id"), pl.col("cand_id").alias("vid")).join(H.s1m.select("di", "entity_id"), on="entity_id").join(
    H.pm.select("qi", pl.col("entity_id").alias("vid")), on="vid").select("qi", "di")
TR = X.filter((pl.col("inzone") == 1) & pl.col("llm_logit").is_not_null()).join(bad_pairs, on=["qi", "di"], how="anti").join(H.bad_di, on="di", how="anti")
TE = X.filter((pl.col("inzone") == 1) & pl.col("llm_logit").is_not_null())
params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, num_threads=16, seed=42, verbose=-1, deterministic=True)
base = E.evaluate_D(p2.decide_m(Vx, 0.5, 0.3))
Yin = pl.read_parquet(f"{W}/hold_A_final_Y.parquet"); rin = E.evaluate_D(H.hybrid_decide(Yin, zq, 0.65, 0.4))
for sc, tc in (("US", "India"), ("India", "US")):
    tr = TR.filter(pl.col("country") == sc)
    b = lgb.train(params, lgb.Dataset(tr.select(H.FEATS).to_numpy(), tr["label"].to_numpy(), feature_name=H.FEATS), 400)
    te = TE.filter(pl.col("country") == tc)
    Y = X.select("qi", "di", "src", "p").join(te.select("qi", "di").with_columns(pl.Series("pnew", b.predict(te.select(H.FEATS).to_numpy()))), on=["qi", "di"], how="left")
    r = E.evaluate_D(H.hybrid_decide(Y, zq, 0.65, 0.4))
    f = lambda R: np.mean([R[(h, tc)] for h in ("TUNE", "REPORT")])
    print(f"arm A trained on {sc} only -> {tc}: F6 {f(base):.5f} -> {f(r):.5f} ({f(r) - f(base):+.5f}); in-domain cross-fit {f(rin):.5f} ({f(rin) - f(base):+.5f})", flush=True)
