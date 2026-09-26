"""Apply arm A to TEST US/IN: zone records re-decided by the combiner (mean of the two cross-fitted half-models) at rule (T, M);
non-zone records keep F6's submitted decisions; caps 5 S2 / 6 S3 per S1 applied jointly (non-zone F6 pairs first).
Writes out/usin_A_decisions.parquet (s1_id, cand_id) + zone p files; prints added/removed vs F6 by country."""
import sys, glob, os, json; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, numpy as np, lightgbm as lgb
import hold_A_final as H
import p2
T, M = float(os.environ.get("T", 0.65)), float(os.environ.get("M", 0.4))
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; O = os.environ.get("OUTDIR", "/home/arush/amlc_ws/agents/r2/f6plus/out"); os.makedirs(O, exist_ok=True)
Z = pl.read_parquet(f"{W}/test_zone_f6p.parquet")   # all candidates of zone records: rebuilt F6 p + CE feats + f6acc
Q = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f"{W}/test_llm_pr/part_*.parquet"))])
print("zone pairs", Z.height, "records", Z["qi"].n_unique(), "qwen pairs", Q.height)
Z = H.qwen_feats(Z.join(Q, on=["qi", "di"], how="left"))
Z = H.p_feats(Z)
zq = H.zone_of(Z)   # recompute zone from ce2 (must equal the scored zone)
print("zone recomputed", zq.height, "records in file", Z["qi"].n_unique())
S = Z.filter(pl.col("llm_logit").is_not_null())
b1 = lgb.Booster(model_file=f"{W}/models_A/A_trainTUNE.txt"); b2 = lgb.Booster(model_file=f"{W}/models_A/A_trainREPORT.txt")
xs = S.select(H.FEATS).to_numpy(); pnew = 0.5 * (b1.predict(xs, num_threads=16) + b2.predict(xs, num_threads=16))
S = S.select("qi", "di", "src").with_columns(pl.Series("pnew", pnew))
Yz = Z.select("qi", "di", "src", "p", "f6acc").join(S.select("qi", "di", "pnew"), on=["qi", "di"], how="left")
Dz = p2.decide_m(Yz.select("qi", "di", "src", pl.col("pnew").fill_null(0.0).alias("p")), T, M, cap2=10**6, cap3=10**6).select("qi", "di", "src", "p")
qm = pl.read_parquet(f"{W}/test_qmap.parquet"); dm = pl.read_parquet(f"{W}/test_dmap.parquet")
F6 = pl.read_parquet(f"{W}/f6_sub_pairs.parquet").filter(pl.col("country") != "France").select("qi", "di")
F6 = F6.join(qm.select("qi", "src"), on="qi")
Dn = F6.join(Yz.select("qi").unique(), on="qi", how="anti").with_columns(pl.lit(2.0).alias("p"))
D = pl.concat([Dn.select("qi", "di", "src", "p"), Dz.with_columns(pl.col("p").cast(pl.Float64))])
D = D.with_columns(pl.col("p").rank("ordinal", descending=True).over(["di", "src"]).alias("_r"))
ncap = D.filter(((pl.col("src") == 2) & (pl.col("_r") > 5)) | ((pl.col("src") == 3) & (pl.col("_r") > 6))).height
D = D.filter(((pl.col("src") == 2) & (pl.col("_r") <= 5)) | ((pl.col("src") == 3) & (pl.col("_r") <= 6))).select("qi", "di")
print("pairs dropped by joint caps", ncap)
out = D.join(qm.select("qi", pl.col("entity_id").alias("cand_id")), on="qi").join(dm.select("di", pl.col("entity_id").alias("s1_id"), "country"), on="di")
out.select("s1_id", "cand_id").write_parquet(f"{O}/usin_A_decisions.parquet")
add = D.join(F6.select("qi", "di"), on=["qi", "di"], how="anti").join(dm.select("di", "country"), on="di")
rem = F6.select("qi", "di").join(D, on=["qi", "di"], how="anti").join(dm.select("di", "country"), on="di")
stats = {"rule": [T, M], "pairs_F6": F6.height, "pairs_new": D.height, "added": dict(add.group_by("country").len().iter_rows()),
         "removed": dict(rem.group_by("country").len().iter_rows()), "zone_records": Yz["qi"].n_unique(), "qwen_pairs": S.height, "cap_drops": ncap}
for c in ("US", "India"):
    s1c = dm.filter(pl.col("country") == c); dd = out.filter(pl.col("country") == c); f6c = F6.join(s1c.select("di"), on="di")
    stats[c] = {"pred_per_s1_new": round(dd.height / s1c.height, 4), "pred_per_s1_F6": round(f6c.height / s1c.height, 4),
                "empty_new": round(1 - dd["s1_id"].n_unique() / s1c.height, 4), "empty_F6": round(1 - f6c["di"].n_unique() / s1c.height, 4)}
print(json.dumps(stats, indent=1)); json.dump(stats, open(f"{O}/usin_A_stats.json", "w"), indent=1)
# zone p files (for postproc / blending): combiner p and rebuilt F6 p for every zone pair (pnew null = not Qwen-scored -> treated 0)
zp = Yz.join(qm.select("qi", pl.col("entity_id").alias("cand_id")), on="qi").join(dm.select("di", pl.col("entity_id").alias("s1_id"), "country"), on="di")
zp = zp.select("s1_id", "cand_id", "src", "country", pl.col("pnew").fill_null(0.0).alias("p"), pl.col("p").alias("p_f6_rebuilt"), "f6acc",
               pl.col("pnew").is_not_null().alias("qwen_scored"))
zp.write_parquet(f"{O}/usin_A_zone_p.parquet"); print("zone p rows", zp.height)
