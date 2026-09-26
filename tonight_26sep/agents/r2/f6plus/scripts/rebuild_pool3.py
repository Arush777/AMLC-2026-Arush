import polars as pl, numpy as np
W="/home/arush/amlc_ws/agents/r2/f6plus/work"; RAW="/home/arush/amlc_ws/raw/dataset/train"
def rd(p): return pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False)
pool=pl.read_parquet(f"{W}/pool_map.parquet")
s2=rd(f"{RAW}/train_source2.tsv").select("entity_id"); s3=rd(f"{RAW}/train_source3.tsv").select("entity_id")
n23=pl.concat([s2,s3]).with_row_index("r")
h1=n23.join(pool.drop("qi"), on="entity_id", maintain_order="left").sort("r").drop("r").with_row_index("qi").with_columns(pl.col("qi").cast(pl.Int32))
s1t=pl.read_parquet(f"{W}/s1train_map.parquet")
V=pl.read_parquet("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet")
L=V.join(h1.select("qi",pl.col("entity_id").alias("vid"),"s1"), on="qi").join(s1t.select("di",pl.col("entity_id").alias("s1id")), on="di")
L=L.with_columns((pl.col("s1")==pl.col("s1id")).fill_null(False).cast(pl.Int8).alias("lab2"))
print("rows", V.height, L.height, "label agree", (L["label"]==L["lab2"]).mean(), "pos", L["label"].sum(), L["lab2"].sum())
h1.write_parquet(f"{W}/pool_map.parquet")
print(h1.head(3))
