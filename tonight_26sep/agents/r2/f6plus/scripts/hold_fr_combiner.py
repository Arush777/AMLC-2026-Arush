"""France-variant combiner on HOLD: base = F6's France model (core_noce p, bg_core CE), + Qwen3.5 on top-3-by-p of p-zone records.
Hybrid decision: non-zone keeps core_noce rule (0.6, 0); zone uses rule (t, m) on the combiner p. Reports:
 (1) in-domain cross-fitted by S1 half (TUNE-chosen rule, REPORT);
 (2) cross-country transfer: combiner trained on one country's S1 pairs, evaluated on the other country (all its HOLD S1).
Saves both-half models for test (France)."""
import sys, glob, json, os; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, numpy as np, lightgbm as lgb, p2
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; M = "/home/arush/amlc_ws/f6/models"; MD = f"{W}/models_FR"; os.makedirs(MD, exist_ok=True)
FR_T, FR_M = 0.6, 0.0
V = pl.read_parquet(f"{M}/lgbm_france_core_noce/v_scores.parquet")
LLMTR = pl.read_parquet("/home/arush/amlc_ws/hf/hub/datasets--Arushhh--amlc-work/snapshots/266d3fe5981ccddabc980bb6f5048cb24493477f/ce/train_pairs.parquet").filter(pl.col("split") == "train").head(500000)
s1m = pl.read_parquet(f"{W}/s1train_map.parquet"); pm = pl.read_parquet(f"{W}/pool_map.parquet")
bad_di = s1m.join(LLMTR.select(pl.col("s1_id").alias("entity_id")).unique(), on="entity_id", how="semi").select("di")
scored = p2._HOLD.join(bad_di, on="di", how="anti")
E = p2.Evaluator(V, scored=scored); Vx = E.Vx
FEATS = ["lp", "prk", "pgap", "p2nd", "ncand", "src", "llm_logit", "qrk", "qgap", "qpnull", "cc", "cc_rank", "cc_gap", "cc_pnull"]
def zone_p(XF):
    t1 = XF.filter(pl.col("prk_full") == 1).select("qi", pl.col("p").alias("p1")); t2 = XF.filter(pl.col("prk_full") == 2).select("qi", pl.col("p").alias("p2"))
    T = t1.join(t2, on="qi", how="left").with_columns(pl.col("p2").fill_null(0.0))
    return T.filter(((pl.col("p1") >= 0.005) & (pl.col("p1") < 0.995)) | ((pl.col("p1") >= 0.5) & (pl.col("p1") - pl.col("p2") < 0.3))).select("qi")
def prep_full(XF):
    """XF: qi, di, src, p, cc, llm_logit (full candidate lists). Adds prk_full, cc feats, qwen feats (top-3 by p)."""
    XF = XF.with_columns(pl.col("p").rank("ordinal", descending=True).over("qi").alias("prk_full"),
                         pl.col("cc").rank("ordinal", descending=True).over("qi").alias("cc_rank"),
                         (pl.col("cc").max().over("qi") - pl.col("cc")).alias("cc_gap"),
                         (pl.col("cc").exp() / (pl.col("cc").exp().sum().over("qi") + 1.0)).alias("cc_pnull"))
    XF = XF.with_columns(pl.when(pl.col("prk_full") <= 3).then(pl.col("llm_logit")).otherwise(None).alias("llm_logit"))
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
def hybrid_decide(Y, zq, t, m, bt=FR_T, bm=FR_M):
    Yn = Y.join(zq, on="qi", how="anti").select("qi", "di", "src", "p")
    Yz = Y.join(zq, on="qi", how="semi").select("qi", "di", "src", pl.col("pnew").fill_null(0.0).alias("p"))
    Dn = p2.decide_m(Yn, bt, bm, cap2=10**6, cap3=10**6); Dz = p2.decide_m(Yz, t, m, cap2=10**6, cap3=10**6)
    D = pl.concat([Dn.select("qi", "di", "src", "p"), Dz.select("qi", "di", "src", "p")])
    D = D.with_columns(pl.col("p").rank("ordinal", descending=True).over(["di", "src"]).alias("_r"))
    return D.filter(((pl.col("src") == 2) & (pl.col("_r") <= 5)) | ((pl.col("src") == 3) & (pl.col("_r") <= 6))).select("qi", "di")
params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, num_threads=16, seed=42, verbose=-1, deterministic=True)
if __name__ == "__main__":
    C = pl.read_parquet(f"{M}/reranker_bg_core/pool_ce.parquet").rename({"ce": "cc"})
    Q = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f"{W}/hold_llm_pr/part_*.parquet")) + sorted(glob.glob(f"{W}/hold_core_llm_pr/part_*.parquet"))]).unique(["qi", "di"])
    XF = V.select("qi", "di", "src", "p").join(C, on=["qi", "di"], how="left").join(Q, on=["qi", "di"], how="left")
    XF = prep_full(XF); zq = zone_p(XF)
    X = p_feats(XF.join(Vx.select("qi", "di"), on=["qi", "di"])).join(p2._S1.select("di", "half", "country"), on="di", how="left")
    X = X.join(Vx.select("qi", "di", "label"), on=["qi", "di"])
    X = X.join(zq.with_columns(pl.lit(1).alias("inzone")), on="qi", how="left").with_columns(pl.col("inzone").fill_null(0))
    bad_pairs = LLMTR.select(pl.col("s1_id").alias("entity_id"), pl.col("cand_id").alias("vid")).join(s1m.select("di", "entity_id"), on="entity_id").join(
        pm.select("qi", pl.col("entity_id").alias("vid")), on="vid").select("qi", "di")
    TR = X.filter((pl.col("inzone") == 1) & pl.col("llm_logit").is_not_null()).join(bad_pairs, on=["qi", "di"], how="anti").join(bad_di, on="di", how="anti")
    TE = X.filter((pl.col("inzone") == 1) & pl.col("llm_logit").is_not_null())
    print("zone records", zq.height, "train pairs", TR.height, "scored-zone pairs", TE.height, "zone pairs w/o qwen", X.filter((pl.col("inzone") == 1) & (pl.col("prk") <= 3) & pl.col("llm_logit").is_null()).height, flush=True)
    base = E.evaluate_D(p2.decide_m(Vx, FR_T, FR_M))
    print("core_noce base (0.6,0): TUNE %.5f REPORT %.5f | US %.5f/%.5f IN %.5f/%.5f" % (base[("TUNE", "mix")], base[("REPORT", "mix")], base[("TUNE", "US")], base[("REPORT", "US")], base[("TUNE", "India")], base[("REPORT", "India")]), flush=True)
    grid = [(t, m) for t in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75) for m in (0.0, 0.2, 0.3, 0.4)]
    # (1) in-domain cross-fit by half
    parts = []
    for trh, teh in (("TUNE", "REPORT"), ("REPORT", "TUNE")):
        tr = TR.filter(pl.col("half") == trh)
        b = lgb.train(params, lgb.Dataset(tr.select(FEATS).to_numpy(), tr["label"].to_numpy(), feature_name=FEATS), 400); b.save_model(f"{MD}/FR_train{trh}.txt")
        te = TE.filter(pl.col("half") == teh); parts.append(te.select("qi", "di").with_columns(pl.Series("pnew", b.predict(te.select(FEATS).to_numpy()))))
        if trh == "TUNE":
            imp = sorted(zip(FEATS, b.feature_importance("gain")), key=lambda x: -x[1]); tot = sum(v for _, v in imp); print("gain", [(k, round(v / tot * 100, 1)) for k, v in imp[:8]])
    Y = X.select("qi", "di", "src", "p").join(pl.concat(parts), on=["qi", "di"], how="left"); Y.write_parquet(f"{W}/hold_FR_Y.parquet")
    rows = []
    for t, m in grid:
        r = E.evaluate_D(hybrid_decide(Y, zq, t, m)); rows.append((t, m, r[("TUNE", "mix")], r[("REPORT", "mix")], r[("REPORT", "US")], r[("REPORT", "India")]))
    rows.sort(key=lambda x: -x[2]); tb = rows[0]
    print("in-domain: TUNE-best", tb[:2], "TUNE %.5f REPORT %.5f (US %.5f IN %.5f) delta REPORT %+.5f" % (tb[2], tb[3], tb[4], tb[5], tb[3] - base[("REPORT", "mix")]))
    for r_ in rows[:8]: print("   ", r_[:2], "TUNE %.5f REPORT %.5f" % (r_[2], r_[3]))
    # without Qwen (control)
    F0 = [f for f in FEATS if f not in ("llm_logit", "qrk", "qgap", "qpnull")]
    parts0 = []
    for trh, teh in (("TUNE", "REPORT"), ("REPORT", "TUNE")):
        tr = TR.filter(pl.col("half") == trh); b = lgb.train(params, lgb.Dataset(tr.select(F0).to_numpy(), tr["label"].to_numpy(), feature_name=F0), 400)
        te = TE.filter(pl.col("half") == teh); parts0.append(te.select("qi", "di").with_columns(pl.Series("pnew", b.predict(te.select(F0).to_numpy()))))
    Y0 = X.select("qi", "di", "src", "p").join(pl.concat(parts0), on=["qi", "di"], how="left")
    r0 = E.evaluate_D(hybrid_decide(Y0, zq, tb[0], tb[1])); print("control no-Qwen at same rule: REPORT %.5f" % r0[("REPORT", "mix")])
    # (2) cross-country transfer
    tr_res = {}
    for src_c, tgt_c in (("US", "India"), ("India", "US")):
        tr = TR.filter(pl.col("country") == src_c)
        b = lgb.train(params, lgb.Dataset(tr.select(FEATS).to_numpy(), tr["label"].to_numpy(), feature_name=FEATS), 400)
        te = TE.filter(pl.col("country") == tgt_c); Yc = X.select("qi", "di", "src", "p").join(te.select("qi", "di").with_columns(pl.Series("pnew", b.predict(te.select(FEATS).to_numpy()))), on=["qi", "di"], how="left")
        # rule chosen on the SOURCE country (TUNE+REPORT of source, using the in-domain cross-fit Y) -> evaluated on target (both halves)
        best_src = max(grid, key=lambda tm: np.mean([E.evaluate_D(hybrid_decide(Y, zq, *tm))[(h, src_c)] for h in ("TUNE", "REPORT")]))
        rc = E.evaluate_D(hybrid_decide(Yc, zq, *best_src))
        tgt_new = np.mean([rc[(h, tgt_c)] for h in ("TUNE", "REPORT")]); tgt_base = np.mean([base[(h, tgt_c)] for h in ("TUNE", "REPORT")])
        rin = E.evaluate_D(hybrid_decide(Y, zq, *best_src)); tgt_in = np.mean([rin[(h, tgt_c)] for h in ("TUNE", "REPORT")])
        print(f"transfer {src_c}->{tgt_c}: rule {best_src}: target base {tgt_base:.5f} -> transferred {tgt_new:.5f} ({tgt_new - tgt_base:+.5f}); in-domain {tgt_in:.5f} ({tgt_in - tgt_base:+.5f})", flush=True)
        tr_res[f"{src_c}->{tgt_c}"] = [best_src, tgt_base, tgt_new, tgt_in]
    json.dump({"base": [base[("TUNE", "mix")], base[("REPORT", "mix")]], "grid": rows, "control_report": r0[("REPORT", "mix")], "transfer": tr_res}, open(f"{W}/hold_FR_res.json", "w"), indent=1, default=str)
