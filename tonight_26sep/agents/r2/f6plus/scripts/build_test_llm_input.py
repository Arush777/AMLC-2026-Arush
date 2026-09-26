import polars as pl
W="/home/arush/amlc_ws/agents/r2/f6plus/work"; N="/home/arush/amlc_ws/blocks/norm"
X = pl.read_parquet(f"{W}/test_ce_all.parquet", columns=["qi","di","ce2_rank","ce2_pnull","country"]).filter(pl.col("country")!="France")
t1 = X.filter(pl.col("ce2_rank")==1).select("qi",pl.col("ce2_pnull").alias("pn1"))
t2 = X.filter(pl.col("ce2_rank")==2).select("qi",pl.col("ce2_pnull").alias("pn2"))
T = t1.join(t2,on="qi",how="left").with_columns(pl.col("pn2").fill_null(0.0))
lowm = (pl.col("pn1")>=0.3)&(pl.col("pn1")-pl.col("pn2")<0.5)
z = T.filter(((pl.col("pn1")>=0.001)&(pl.col("pn1")<0.999))|lowm).with_columns(
    pl.when(((pl.col("pn1")>=0.005)&(pl.col("pn1")<0.995))|lowm).then(0).otherwise(1).alias("tier"))
P = X.join(z.select("qi","tier"),on="qi").filter(pl.col("ce2_rank")<=3).select("qi","di","tier")
qm = pl.read_parquet(f"{W}/test_qmap.parquet").select("qi",pl.col("entity_id").alias("vid"))
dm = pl.read_parquet(f"{W}/test_dmap.parquet").select("di",pl.col("entity_id").alias("sid"))
def texts(tabs):
    d = pl.concat([pl.read_parquet(f"{N}/{t}.parquet", columns=["entity_id","raw_name","raw_address"]) for t in tabs])
    a = pl.col("raw_address").fill_null("").str.strip_chars(); n = pl.col("raw_name").fill_null("").str.strip_chars()
    return d.select("entity_id", pl.when(a != "").then(n + " | " + a).otherwise(n).alias("text"))
ta = texts(["t1"]).rename({"entity_id":"sid","text":"text_a"}); tb = texts(["t2","t3"]).rename({"entity_id":"vid","text":"text_b"})
P = P.join(qm,on="qi").join(dm,on="di").join(ta,on="sid",how="left").join(tb,on="vid",how="left")
print("pairs", P.height, "tiers", dict(P.group_by("tier").len().iter_rows()), "missing", P["text_a"].null_count(), P["text_b"].null_count())
P.sort("tier","qi","di").select("qi","di","text_a","text_b").write_parquet(f"{W}/test_llm_in.parquet")
