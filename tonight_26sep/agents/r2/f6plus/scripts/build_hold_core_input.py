"""HOLD pairs for the France-variant combiner: records with F6 core_noce p1 in [0.005,0.995) or (p1>=0.5 and p1-p2<0.3),
top-3 by core_noce p, minus pairs already Qwen-scored."""
import polars as pl
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; N = "/home/arush/amlc_ws/blocks/norm"; M = "/home/arush/amlc_ws/f6/models"
V = pl.read_parquet(f"{M}/lgbm_france_core_noce/v_scores.parquet").select("qi", "di", "p")
V = V.with_columns(pl.col("p").rank("ordinal", descending=True).over("qi").alias("prk"))
t1 = V.filter(pl.col("prk") == 1).select("qi", pl.col("p").alias("p1")); t2 = V.filter(pl.col("prk") == 2).select("qi", pl.col("p").alias("p2"))
T = t1.join(t2, on="qi", how="left").with_columns(pl.col("p2").fill_null(0.0))
z = T.filter(((pl.col("p1") >= 0.005) & (pl.col("p1") < 0.995)) | ((pl.col("p1") >= 0.5) & (pl.col("p1") - pl.col("p2") < 0.3))).select("qi")
P = V.join(z, on="qi").filter(pl.col("prk") <= 3).select("qi", "di")
done = pl.read_parquet(f"{W}/hold_llm_in.parquet", columns=["qi", "di"])
P = P.join(done, on=["qi", "di"], how="anti")
pm = pl.read_parquet(f"{W}/pool_map.parquet").select("qi", pl.col("entity_id").alias("vid"))
sm = pl.read_parquet(f"{W}/s1train_map.parquet").select("di", pl.col("entity_id").alias("sid"))
def texts(tabs):
    d = pl.concat([pl.read_parquet(f"{N}/{t}.parquet", columns=["entity_id", "raw_name", "raw_address"]) for t in tabs])
    a = pl.col("raw_address").fill_null("").str.strip_chars(); n = pl.col("raw_name").fill_null("").str.strip_chars()
    return d.select("entity_id", pl.when(a != "").then(n + " | " + a).otherwise(n).alias("text"))
ta = texts(["s1"]).rename({"entity_id": "sid", "text": "text_a"}); tb = texts(["s2", "s3"]).rename({"entity_id": "vid", "text": "text_b"})
P = P.join(pm, on="qi").join(sm, on="di").join(ta, on="sid", how="left").join(tb, on="vid", how="left")
print("zone records", z.height, "pairs to score", P.height, "missing", P["text_a"].null_count(), P["text_b"].null_count())
P.sort("qi", "di").select("qi", "di", "text_a", "text_b").write_parquet(f"{W}/hold_core_llm_in.parquet")
