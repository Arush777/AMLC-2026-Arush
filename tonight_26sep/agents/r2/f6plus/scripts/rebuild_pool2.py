import polars as pl, numpy as np, time
W="/home/arush/amlc_ws/agents/r2/f6plus/work"; RAW="/home/arush/amlc_ws/raw/dataset/train"
def rd(p): return pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False)
pool=pl.read_parquet(f"{W}/pool_map.parquet")
s2=rd(f"{RAW}/train_source2.tsv").select("entity_id"); s3=rd(f"{RAW}/train_source3.tsv").select("entity_id")
n23=pl.concat([s2,s3]).with_row_index("r")
V=pl.read_parquet("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet")
q=V.select("qi","src","country","grp").unique("qi")
def check(order_df, name):
    o=order_df.with_row_index("qi2").with_columns(pl.col("qi2").cast(pl.Int32))
    j=q.join(o.select(pl.col("qi2").alias("qi"),pl.col("src").alias("src_p"),pl.col("country").alias("c_p"),"s1_split"), on="qi", how="left")
    print(name, "src agree", (j["src"]==j["src_p"]).mean(), "country agree", (j["country"]==j["c_p"]).mean())
    return o
# H1: pool members in n23 order
h1=n23.join(pool.drop("qi"), on="entity_id", maintain_order="left").sort("r")
check(h1, "H1 n23 order")
# H2: matched in some order + unmatched sorted: check qi ranges of D_v
print("D_v qi min", q.filter(pl.col("grp")=="D_v")["qi"].min(), "HOLD qi max", q.filter(pl.col("grp")=="HOLD")["qi"].max(), "n matched", pool.filter(pl.col("s1_split").is_not_null()).height)
print(q.sort("qi").head(10)); print(q.sort("qi").tail(5))
