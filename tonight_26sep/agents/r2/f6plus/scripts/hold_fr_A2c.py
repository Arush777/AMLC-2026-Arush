"""FR-A2: France-variant combiner + our France v3 (fr_all) probability as extra features. v3 on HOLD = fr_all OOF (300k-S1 universe; NaN
elsewhere). Gates as FR-A: in-domain cross-fit (TUNE rule -> REPORT) and US->IN / IN->US transfer; also on the v3-covered S1 subset."""
import sys, glob, json, os; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, numpy as np, lightgbm as lgb, p2
import hold_fr_combiner as F
W = F.W; MD = f"{W}/models_FR2"; os.makedirs(MD, exist_ok=True)
FEATS_A = F.FEATS; FEATS_A2 = F.FEATS + ["v3_cal", "v3_lraw", "v3_rank", "v3_gap"]
FEATS_A2C = FEATS_A2 + ["v3_cov"]
def v3_feats(X):
    lg = (pl.col("v3_raw").clip(1e-7, 1 - 1e-7) / (1 - pl.col("v3_raw").clip(1e-7, 1 - 1e-7))).log()
    return X.with_columns(lg.alias("v3_lraw"), pl.col("v3_cal").rank("ordinal", descending=True).over("qi").alias("v3_rank"),
                          (pl.col("v3_cal").max().over("qi") - pl.col("v3_cal")).alias("v3_gap"))
if __name__ == "__main__":
    V = F.V; E = F.E; Vx = F.Vx
    o = pl.read_parquet("/home/arush/amlc_ws/agents/r2/fr_features/runs/fr_all/oof.parquet").select("s1_id", "cand_id", pl.col("raw").alias("v3_raw"), pl.col("cal").alias("v3_cal"))
    pm = pl.read_parquet(f"{W}/pool_map.parquet").select("qi", pl.col("entity_id").alias("cand_id"))
    sm = pl.read_parquet(f"{W}/s1train_map.parquet").select("di", pl.col("entity_id").alias("s1_id"))
    C = pl.read_parquet(f"{F.M}/reranker_bg_core/pool_ce.parquet").rename({"ce": "cc"})
    Q = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f"{W}/hold_llm_pr/part_*.parquet")) + sorted(glob.glob(f"{W}/hold_core_llm_pr/part_*.parquet"))]).unique(["qi", "di"])
    XF = V.select("qi", "di", "src", "p").join(C, on=["qi", "di"], how="left").join(Q, on=["qi", "di"], how="left")
    XF = F.prep_full(XF); zq = F.zone_p(XF)
    XF = XF.join(pm, on="qi").join(sm, on="di").join(o, on=["s1_id", "cand_id"], how="left"); XF = v3_feats(XF)
    XF = XF.join(o.select("s1_id").unique().with_columns(pl.lit(1).alias("v3_cov")), on="s1_id", how="left").with_columns(pl.col("v3_cov").fill_null(0))
    X = F.p_feats(XF.join(Vx.select("qi", "di"), on=["qi", "di"])).join(p2._S1.select("di", "half", "country"), on="di", how="left")
    X = X.join(Vx.select("qi", "di", "label"), on=["qi", "di"])
    X = X.join(zq.with_columns(pl.lit(1).alias("inzone")), on="qi", how="left").with_columns(pl.col("inzone").fill_null(0))
    bad_pairs = F.LLMTR.select(pl.col("s1_id").alias("entity_id"), pl.col("cand_id").alias("vid")).join(F.s1m.select("di", "entity_id"), on="entity_id").join(
        F.pm.select("qi", pl.col("entity_id").alias("vid")), on="vid").select("qi", "di")
    TR = X.filter((pl.col("inzone") == 1) & pl.col("llm_logit").is_not_null()).join(bad_pairs, on=["qi", "di"], how="anti").join(F.bad_di, on="di", how="anti")
    TE = X.filter((pl.col("inzone") == 1) & pl.col("llm_logit").is_not_null())
    print("train pairs", TR.height, "with v3", TR["v3_cal"].is_not_null().sum(), flush=True)
    # covered-S1 evaluator (HOLD S1 in the v3 universe, minus LLM-train S1)
    cov_di = sm.join(o.select("s1_id").unique(), on="s1_id", how="semi").select("di")
    Ecov = p2.Evaluator(V, scored=F.scored.join(cov_di, on="di", how="semi"))
    grid = [(t, m) for t in (0.5, 0.55, 0.6, 0.65, 0.7) for m in (0.0, 0.2, 0.3, 0.4)]
    res = {}
    for name, feats in (("FR-A2c", FEATS_A2C),):
        parts = []
        for trh, teh in (("TUNE", "REPORT"), ("REPORT", "TUNE")):
            tr = TR.filter(pl.col("half") == trh)
            b = lgb.train(F.params, lgb.Dataset(tr.select(feats).to_numpy(), tr["label"].to_numpy(), feature_name=feats), 400)
            if name == "FR-A2c": b.save_model(f"{MD}/FR2c_train{trh}.txt")
            te = TE.filter(pl.col("half") == teh); parts.append(te.select("qi", "di").with_columns(pl.Series("pnew", b.predict(te.select(feats).to_numpy()))))
        Y = X.select("qi", "di", "src", "p").join(pl.concat(parts), on=["qi", "di"], how="left")
        rows = []
        for t, m in grid:
            D = F.hybrid_decide(Y, zq, t, m); r = E.evaluate_D(D); rc = Ecov.evaluate_D(D)
            rows.append((t, m, r[("TUNE", "mix")], r[("REPORT", "mix")], rc[("TUNE", "mix")], rc[("REPORT", "mix")]))
        tb = max(rows, key=lambda x: x[2])
        out = {"rule": tb[:2], "all_TUNE": tb[2], "all_REPORT": tb[3], "cov_TUNE": tb[4], "cov_REPORT": tb[5]}
        for sc, tc in (("US", "India"), ("India", "US")):
            tr = TR.filter(pl.col("country") == sc)
            b = lgb.train(F.params, lgb.Dataset(tr.select(feats).to_numpy(), tr["label"].to_numpy(), feature_name=feats), 400)
            te = TE.filter(pl.col("country") == tc)
            Yc = X.select("qi", "di", "src", "p").join(te.select("qi", "di").with_columns(pl.Series("pnew", b.predict(te.select(feats).to_numpy()))), on=["qi", "di"], how="left")
            best_src = max(grid, key=lambda tm: np.mean([E.evaluate_D(F.hybrid_decide(Y, zq, *tm))[(h, sc)] for h in ("TUNE", "REPORT")]))
            D = F.hybrid_decide(Yc, zq, *best_src); rc_all = E.evaluate_D(D); rc_cov = Ecov.evaluate_D(D)
            out[f"{sc}->{tc}"] = {"rule": best_src, "all": float(np.mean([rc_all[(h, tc)] for h in ("TUNE", "REPORT")])),
                                  "cov": float(np.mean([rc_cov[(h, tc)] for h in ("TUNE", "REPORT")]))}
        res[name] = out; print(name, json.dumps(out), flush=True)
    base = E.evaluate_D(p2.decide_m(Vx, F.FR_T, F.FR_M)); bcov = Ecov.evaluate_D(p2.decide_m(Vx, F.FR_T, F.FR_M))
    res["base"] = {"all_REPORT": base[("REPORT", "mix")], "cov_REPORT": bcov[("REPORT", "mix")],
                   "US_all": float(np.mean([base[(h, "US")] for h in ("TUNE", "REPORT")])), "IN_all": float(np.mean([base[(h, "India")] for h in ("TUNE", "REPORT")])),
                   "US_cov": float(np.mean([bcov[(h, "US")] for h in ("TUNE", "REPORT")])), "IN_cov": float(np.mean([bcov[(h, "India")] for h in ("TUNE", "REPORT")]))}
    print("base", json.dumps(res["base"])); json.dump(res, open(f"{W}/hold_FR_A2c_res.json", "w"), indent=1, default=str)
