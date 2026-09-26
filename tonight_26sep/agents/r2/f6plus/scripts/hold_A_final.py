"""Final arm A on HOLD: cross-fitted half-models (saved for test), HYBRID decision exactly as deployed on test:
non-zone records keep F6's rule (0.5, 0.3) on F6 p; zone records are re-decided on the combiner p with rule (t, m); caps 5/6 jointly.
Prints the full (t, m) grid (TUNE / REPORT) for sensitivity."""
import sys, glob, json, os; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, numpy as np, lightgbm as lgb, p2
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; MD = f"{W}/models_A"; os.makedirs(MD, exist_ok=True)
V = pl.read_parquet("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet")
LLMTR = pl.read_parquet("/home/arush/amlc_ws/hf/hub/datasets--Arushhh--amlc-work/snapshots/266d3fe5981ccddabc980bb6f5048cb24493477f/ce/train_pairs.parquet").filter(pl.col("split") == "train").head(500000)
s1m = pl.read_parquet(f"{W}/s1train_map.parquet"); pm = pl.read_parquet(f"{W}/pool_map.parquet")
bad_di = s1m.join(LLMTR.select(pl.col("s1_id").alias("entity_id")).unique(), on="entity_id", how="semi").select("di")
scored = p2._HOLD.join(bad_di, on="di", how="anti")
E = p2.Evaluator(V, scored=scored); Vx = E.Vx
FEATS = ["lp", "prk", "pgap", "p2nd", "ncand", "src", "llm_logit", "qrk", "qgap", "qpnull", "ce2", "ce2_rank", "ce2_gap", "ce2_pnull", "ce3", "ce3_pnull", "ce4", "ce4_pnull"]
def zone_of(XF):
    t1 = XF.filter(pl.col("ce2_rank") == 1).select("qi", pl.col("ce2_pnull").alias("pn1"))
    t2 = XF.filter(pl.col("ce2_rank") == 2).select("qi", pl.col("ce2_pnull").alias("pn2"))
    T = t1.join(t2, on="qi", how="left").with_columns(pl.col("pn2").fill_null(0.0))
    return T.filter(((pl.col("pn1") >= 0.001) & (pl.col("pn1") < 0.999)) | ((pl.col("pn1") >= 0.3) & (pl.col("pn1") - pl.col("pn2") < 0.5))).select("qi")
def qwen_feats(XF):
    XF = XF.with_columns(pl.when(pl.col("ce2_rank") <= 3).then(pl.col("llm_logit")).otherwise(None).alias("llm_logit"))
    return XF.with_columns(pl.col("llm_logit").rank("ordinal", descending=True).over("qi").alias("qrk"),
                           (pl.col("llm_logit").max().over("qi") - pl.col("llm_logit")).alias("qgap"),
                           (pl.col("llm_logit").exp() / (pl.col("llm_logit").exp().sum().over("qi") + 1.0)).alias("qpnull"))
def p_feats(X):
    lg = (pl.col("p").clip(1e-6, 1 - 1e-6) / (1 - pl.col("p").clip(1e-6, 1 - 1e-6))).log()
    X = X.with_columns(lg.alias("lp"), pl.col("p").max().over("qi").alias("pmax"), pl.col("p").rank("ordinal", descending=True).over("qi").alias("prk"),
                       pl.len().over("qi").alias("ncand"))
    X = X.with_columns((pl.col("pmax") - pl.col("p")).alias("pgap"))
    p2nd = X.filter(pl.col("prk") == 2).select("qi", pl.col("p").alias("p2nd"))
    return X.join(p2nd, on="qi", how="left").with_columns(pl.col("p2nd").fill_null(0.0))
def hybrid_decide(Y, zq, t, m):
    """Y: qi, di, src, p (F6 p), pnew (combiner p, zone pairs; null elsewhere). Non-zone: F6 rule (0.5, 0.3) on p. Zone: rule (t, m) on pnew.
    Caps 5 S2 / 6 S3 per S1 applied jointly on the decision score (p for non-zone, pnew for zone)."""
    Yn = Y.join(zq, on="qi", how="anti").select("qi", "di", "src", "p")
    Yz = Y.join(zq, on="qi", how="semi").select("qi", "di", "src", pl.col("pnew").fill_null(0.0).alias("p"))
    Dn = p2.decide_m(Yn, 0.5, 0.3, cap2=10**6, cap3=10**6); Dz = p2.decide_m(Yz, t, m, cap2=10**6, cap3=10**6)
    D = pl.concat([Dn.select("qi", "di", "src", "p"), Dz.select("qi", "di", "src", "p")])
    D = D.with_columns(pl.col("p").rank("ordinal", descending=True).over(["di", "src"]).alias("_r"))
    return D.filter(((pl.col("src") == 2) & (pl.col("_r") <= 5)) | ((pl.col("src") == 3) & (pl.col("_r") <= 6))).select("qi", "di")
if __name__ == "__main__":
    XF = pl.read_parquet(f"{W}/hold_V_ce.parquet")
    Q = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f"{W}/hold_llm_pr/part_*.parquet"))])
    XF = qwen_feats(XF.join(Q, on=["qi", "di"], how="left"))
    zq = zone_of(XF)
    X = p_feats(XF.join(Vx.select("qi", "di"), on=["qi", "di"])).join(p2._S1.select("di", "half"), on="di", how="left")
    X = X.join(zq.with_columns(pl.lit(1).alias("inzone")), on="qi", how="left").with_columns(pl.col("inzone").fill_null(0))
    bad_pairs = LLMTR.select(pl.col("s1_id").alias("entity_id"), pl.col("cand_id").alias("vid")).join(s1m.select("di", "entity_id"), on="entity_id").join(
        pm.select("qi", pl.col("entity_id").alias("vid")), on="vid").select("qi", "di")
    TR = X.filter((pl.col("inzone") == 1) & pl.col("llm_logit").is_not_null()).join(bad_pairs, on=["qi", "di"], how="anti").join(bad_di, on="di", how="anti")
    TE = X.filter((pl.col("inzone") == 1) & pl.col("llm_logit").is_not_null())
    params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, num_threads=16, seed=42, verbose=-1, deterministic=True)
    parts = []
    for trh, teh in (("TUNE", "REPORT"), ("REPORT", "TUNE")):
        tr = TR.filter(pl.col("half") == trh)
        b = lgb.train(params, lgb.Dataset(tr.select(FEATS).to_numpy(), tr["label"].to_numpy(), feature_name=FEATS), 400)
        b.save_model(f"{MD}/A_train{trh}.txt")
        te = TE.filter(pl.col("half") == teh); parts.append(te.select("qi", "di").with_columns(pl.Series("pnew", b.predict(te.select(FEATS).to_numpy()))))
    Y = X.select("qi", "di", "src", "p").join(pl.concat(parts), on=["qi", "di"], how="left")
    Y.write_parquet(f"{W}/hold_A_final_Y.parquet")
    base = E.evaluate_D(p2.decide_m(Vx, 0.5, 0.3))
    print("F6 (0.5,0.3): TUNE %.5f REPORT %.5f" % (base[("TUNE", "mix")], base[("REPORT", "mix")]), flush=True)
    rows = []
    for t in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        for m in (0.2, 0.3, 0.4, 0.5):
            r = E.evaluate_D(hybrid_decide(Y, zq, t, m))
            rows.append({"t": t, "m": m, "TUNE": r[("TUNE", "mix")], "REPORT": r[("REPORT", "mix")], "REP_US": r[("REPORT", "US")], "REP_IN": r[("REPORT", "India")],
                         "dREPORT": r[("REPORT", "mix")] - base[("REPORT", "mix")]})
    R = pl.DataFrame(rows).sort("TUNE", descending=True); pl.Config.set_tbl_rows(40); pl.Config.set_float_precision(5)
    print(R); R.write_parquet(f"{W}/hold_A_final_grid.parquet")
    json.dump({"F6_base": [base[("TUNE", "mix")], base[("REPORT", "mix")]], "grid": rows}, open(f"{W}/hold_A_final_grid.json", "w"), indent=1)
