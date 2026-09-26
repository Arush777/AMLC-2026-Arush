"""F6 France rebuild step 6: core_noce LightGBM on rebuilt features + bg_core scores -> p; F6 rule t=0.60, m=0, caps 5/6;
compare with F6's submitted France pairs."""
import sys, json, numpy as np, polars as pl, lightgbm as lgb
sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts"); import p2
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; M = "/home/arush/amlc_ws/f6/models/lgbm_france_core_noce"
S = json.load(open(f"{M}/summary.json")); feats = S["feats"]
X = pl.read_parquet(f"{W}/fr/feat.parquet")
C = pl.read_parquet(f"{W}/fr/core_ce.parquet").select(pl.col("qi").cast(pl.Int32), pl.col("di").cast(pl.Int32), pl.col("ce").alias("ce2"))
X = X.join(C, on=["qi", "di"], how="left")
X = X.with_columns(pl.col("ce2").rank("ordinal", descending=True).over("qi").cast(pl.Int16).alias("ce2_rank"),
                   (pl.col("ce2").max().over("qi") - pl.col("ce2")).alias("ce2_gap"),
                   (pl.col("ce2").exp() / (pl.col("ce2").exp().sum().over("qi") + 1.0)).alias("ce2_pnull"))
bst = lgb.Booster(model_file=f"{M}/lgbm.txt")
p = bst.predict(X.select(feats).to_numpy(), num_iteration=S["iters"], num_threads=16)
Y = X.select("qi", "di", "src").with_columns(pl.Series("p", p))
Y.write_parquet(f"{W}/fr/f6_fr_p.parquet")
D = p2.decide_m(Y, 0.6, 0.0).select("qi", "di")
F6 = pl.read_parquet(f"{W}/f6_sub_pairs.parquet").filter(pl.col("country") == "France").select("qi", "di")
inter = D.join(F6, on=["qi", "di"]).height
print(f"rebuilt France decisions {D.height:,} vs F6 submitted {F6.height:,}: common {inter:,}; jaccard {inter / (D.height + F6.height - inter):.4f}")
print("F6 pairs in rebuilt candidates:", F6.join(Y, on=["qi", "di"]).height / F6.height)
D.write_parquet(f"{W}/fr/f6_fr_rebuilt_decisions.parquet")
