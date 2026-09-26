"""France: apply the France-variant combiner (trained on US/IN HOLD with F6 core_noce p + bg_core + Qwen) to F6's rebuilt France p.
Zone = p1 in [0.005,0.995) or (p1>=0.5 & p1-p2<0.3) on the rebuilt core_noce p; Qwen on top-3 by p (existing T1 France scores reused,
missing pairs scored separately into work/fr_llm_pr). Non-zone records keep F6's submitted France decisions; joint caps 5/6.
Writes out/fr_FR_decisions.parquet (s1_id, cand_id) + out/fr_FR_zone_p.parquet; prints label-free sanity stats."""
import sys, glob, os, json; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, numpy as np, lightgbm as lgb
import p2
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; O = os.environ.get("OUTDIR", "/home/arush/amlc_ws/agents/r2/f6plus/out"); os.makedirs(O, exist_ok=True)
T, M = float(os.environ.get("T", 0.6)), float(os.environ.get("M", 0.0))
FEATS = ["lp", "prk", "pgap", "p2nd", "ncand", "src", "llm_logit", "qrk", "qgap", "qpnull", "cc", "cc_rank", "cc_gap", "cc_pnull", "v3_cal", "v3_lraw", "v3_rank", "v3_gap"]
qm = pl.read_parquet(f"{W}/test_qmap.parquet"); dm = pl.read_parquet(f"{W}/test_dmap.parquet")
Y = pl.read_parquet(f"{W}/fr/f6_fr_p.parquet")   # qi, di, src, p (rebuilt F6 France p)
C = pl.read_parquet(f"{W}/fr/core_ce.parquet").select(pl.col("qi").cast(pl.Int32), pl.col("di").cast(pl.Int32), pl.col("ce").alias("cc"))
X = Y.join(C, on=["qi", "di"], how="left").join(qm.select("qi", pl.col("entity_id").alias("cand_id")), on="qi").join(dm.select("di", pl.col("entity_id").alias("s1_id")), on="di")
Q1 = pl.read_parquet("/home/arush/amlc_ws/fv2/tables/scores_q35_fr_test.parquet").select("s1_id", "cand_id", "llm_logit")
fs = sorted(glob.glob(f"{W}/fr_llm_pr*/part_*.parquet"))
Q2 = pl.concat([pl.read_parquet(f) for f in fs]).join(qm.select("qi", pl.col("entity_id").alias("cand_id")), on="qi").join(
    dm.select("di", pl.col("entity_id").alias("s1_id")), on="di").select("s1_id", "cand_id", "llm_logit") if fs else Q1.head(0)
Q = pl.concat([Q1, Q2]).unique(["s1_id", "cand_id"], keep="last")
X = X.join(Q, on=["s1_id", "cand_id"], how="left")
V3 = pl.read_parquet("/home/arush/amlc_ws/agents/r2/fr_features/runs/fr_all/fr_pred/pair_probs.parquet").select("s1_id", "cand_id", pl.col("raw").alias("v3_raw"), pl.col("cal").alias("v3_cal"))
X = X.join(V3, on=["s1_id", "cand_id"], how="left")
X = X.with_columns(((pl.col("v3_raw").clip(1e-7, 1 - 1e-7) / (1 - pl.col("v3_raw").clip(1e-7, 1 - 1e-7))).log()).alias("v3_lraw"),
                   pl.col("v3_cal").rank("ordinal", descending=True).over("qi").alias("v3_rank"), (pl.col("v3_cal").max().over("qi") - pl.col("v3_cal")).alias("v3_gap"))
print("France pairs with v3", X["v3_cal"].is_not_null().sum(), "of", X.height, flush=True)
X = X.with_columns(pl.col("p").rank("ordinal", descending=True).over("qi").alias("prk_full"),
                   pl.col("cc").rank("ordinal", descending=True).over("qi").alias("cc_rank"), (pl.col("cc").max().over("qi") - pl.col("cc")).alias("cc_gap"),
                   (pl.col("cc").exp() / (pl.col("cc").exp().sum().over("qi") + 1.0)).alias("cc_pnull"))
t1 = X.filter(pl.col("prk_full") == 1).select("qi", pl.col("p").alias("p1")); t2 = X.filter(pl.col("prk_full") == 2).select("qi", pl.col("p").alias("p2"))
Tt = t1.join(t2, on="qi", how="left").with_columns(pl.col("p2").fill_null(0.0))
zq = Tt.filter(((pl.col("p1") >= 0.005) & (pl.col("p1") < 0.995)) | ((pl.col("p1") >= 0.5) & (pl.col("p1") - pl.col("p2") < 0.3))).select("qi")
X = X.with_columns(pl.when(pl.col("prk_full") <= 3).then(pl.col("llm_logit")).otherwise(None).alias("llm_logit"))
need = X.join(zq, on="qi", how="semi").filter((pl.col("prk_full") <= 3) & pl.col("llm_logit").is_null())
print("France records", X["qi"].n_unique(), "zone records", zq.height, "zone top-3 pairs", X.join(zq, on="qi", how="semi").filter(pl.col("prk_full") <= 3).height, "missing Qwen", need.height, flush=True)
if os.environ.get("WRITE_NEED"):
    N = "/home/arush/amlc_ws/blocks/norm"
    def texts(tabs):
        d = pl.concat([pl.read_parquet(f"{N}/{t}.parquet", columns=["entity_id", "raw_name", "raw_address"]) for t in tabs])
        a = pl.col("raw_address").fill_null("").str.strip_chars(); n = pl.col("raw_name").fill_null("").str.strip_chars()
        return d.select("entity_id", pl.when(a != "").then(n + " | " + a).otherwise(n).alias("text"))
    nd = need.select("qi", "di", "s1_id", "cand_id").join(texts(["t1"]).rename({"entity_id": "s1_id", "text": "text_a"}), on="s1_id", how="left").join(
        texts(["t2", "t3"]).rename({"entity_id": "cand_id", "text": "text_b"}), on="cand_id", how="left")
    nd.select("qi", "di", "text_a", "text_b").write_parquet(f"{W}/fr_llm_in.parquet"); print("wrote need file", nd.height); sys.exit(0)
X = X.with_columns(pl.col("llm_logit").rank("ordinal", descending=True).over("qi").alias("qrk"), (pl.col("llm_logit").max().over("qi") - pl.col("llm_logit")).alias("qgap"),
                   (pl.col("llm_logit").exp() / (pl.col("llm_logit").exp().sum().over("qi") + 1.0)).alias("qpnull"))
lg = (pl.col("p").clip(1e-6, 1 - 1e-6) / (1 - pl.col("p").clip(1e-6, 1 - 1e-6))).log()
X = X.with_columns(lg.alias("lp"), pl.col("p").max().over("qi").alias("pmax"), pl.col("prk_full").alias("prk"), pl.len().over("qi").alias("ncand"))
X = X.with_columns((pl.col("pmax") - pl.col("p")).alias("pgap")).join(X.filter(pl.col("prk_full") == 2).select("qi", pl.col("p").alias("p2nd")), on="qi", how="left").with_columns(pl.col("p2nd").fill_null(0.0))
S = X.join(zq, on="qi", how="semi").filter(pl.col("llm_logit").is_not_null())
b1 = lgb.Booster(model_file=f"{W}/models_FR2/FR2_trainTUNE.txt"); b2 = lgb.Booster(model_file=f"{W}/models_FR2/FR2_trainREPORT.txt")
xs = S.select(FEATS).to_numpy(); S = S.select("qi", "di").with_columns(pl.Series("pnew", 0.5 * (b1.predict(xs, num_threads=16) + b2.predict(xs, num_threads=16))))
Yz = X.join(zq, on="qi", how="semi").select("qi", "di", "src", "p").join(S, on=["qi", "di"], how="left")
Dz = p2.decide_m(Yz.select("qi", "di", "src", pl.col("pnew").fill_null(0.0).alias("p")), T, M, cap2=10**6, cap3=10**6).select("qi", "di", "src", "p")
F6 = pl.read_parquet(f"{W}/f6_sub_pairs.parquet").filter(pl.col("country") == "France").select("qi", "di").join(qm.select("qi", "src"), on="qi")
Dn = F6.join(zq, on="qi", how="anti").with_columns(pl.lit(2.0).alias("p"))
D = pl.concat([Dn.select("qi", "di", "src", "p"), Dz.with_columns(pl.col("p").cast(pl.Float64))])
D = D.with_columns(pl.col("p").rank("ordinal", descending=True).over(["di", "src"]).alias("_r"))
D = D.filter(((pl.col("src") == 2) & (pl.col("_r") <= 5)) | ((pl.col("src") == 3) & (pl.col("_r") <= 6))).select("qi", "di")
out = D.join(qm.select("qi", pl.col("entity_id").alias("cand_id")), on="qi").join(dm.select("di", pl.col("entity_id").alias("s1_id")), on="di")
out.select("s1_id", "cand_id").write_parquet(f"{O}/fr_A2_decisions.parquet")
nS1 = dm.filter(pl.col("country") == "France").height
add = D.join(F6.select("qi", "di"), on=["qi", "di"], how="anti").height; rem = F6.select("qi", "di").join(D, on=["qi", "di"], how="anti").height
hist = lambda d: d.group_by("di").agg(pl.len().alias("k")).group_by("k").agg(pl.len().alias("n")).sort("k").rows()
st = {"rule": [T, M], "zone_records": zq.height, "pairs_F6": F6.height, "pairs_new": D.height, "added": add, "removed": rem,
      "pred_per_s1_new": round(D.height / nS1, 4), "pred_per_s1_F6": round(F6.height / nS1, 4),
      "empty_new": round(1 - D["di"].n_unique() / nS1, 4), "empty_F6": round(1 - F6["di"].n_unique() / nS1, 4),
      "khist_new": hist(D), "khist_F6": hist(F6)}
print(json.dumps(st)); json.dump(st, open(f"{O}/fr_A2_stats.json", "w"), indent=1)
Yz.join(qm.select("qi", pl.col("entity_id").alias("cand_id")), on="qi").join(dm.select("di", pl.col("entity_id").alias("s1_id")), on="di").select(
    "s1_id", "cand_id", "src", pl.col("p").alias("p_f6_rebuilt"), pl.col("pnew").alias("p_combiner")).write_parquet(f"{O}/fr_A2_zone_p.parquet")
