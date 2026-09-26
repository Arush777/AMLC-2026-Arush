"""Rebuild F6/v1 split + pool_q order (qi -> vendor entity id) and s1_train order (di -> S1 id); verify against v_scores labels."""
import polars as pl, numpy as np, time
T0=time.time()
RAW="/home/arush/amlc_ws/raw/dataset/train"; W="/home/arush/amlc_ws/agents/r2/f6plus/work"
def rd(p): return pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False)
s1raw=rd(f"{RAW}/train_source1.tsv"); s2=rd(f"{RAW}/train_source2.tsv"); s3=rd(f"{RAW}/train_source3.tsv")
gt=rd(f"{RAW}/train_ground_truth.tsv")
pairs=(gt.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m")
       .with_columns(pl.col("m").str.strip_chars()).filter(pl.col("m").is_not_null() & (pl.col("m")!="")))
s23=pl.concat([s2.select("entity_id","country").with_columns(pl.lit(2).alias("src")), s3.select("entity_id","country").with_columns(pl.lit(3).alias("src"))])
pairs=pairs.join(s23.select(pl.col("entity_id").alias("m"),"src"), on="m", how="left", maintain_order="left")
print("pairs", pairs.height, time.time()-T0)
# split (seed 42) exactly as v1 split.py
rng=np.random.default_rng(42)
s1=s1raw.select("entity_id","country").sort("entity_id")
parts=[]
for (c,), g in s1.group_by(["country"], maintain_order=True):
    ids=g["entity_id"].to_numpy(); perm=rng.permutation(len(ids))
    nh=int(round(.10*len(ids))); nm=int(round(.05*len(ids)))
    sp=np.empty(len(ids),dtype=object); sp[perm[:nh]]="HOLD"; sp[perm[nh:nh+nm]]="MT"; sp[perm[nh+nm:]]="ENC"
    for grp in ("HOLD","MT"):
        idx=np.where(sp==grp)[0]; rng.choice(idx, int(round(.53*len(idx))), replace=False)
    parts.append(pl.DataFrame({"entity_id":ids,"country":[c]*len(ids),"split":sp.tolist()}))
    print("group", c, len(ids))
sp=pl.concat(parts)
unmatched=s23.join(pairs.select(pl.col("m").alias("entity_id")), on="entity_id", how="anti").sort("entity_id")
lab=pairs.join(sp.select(pl.col("entity_id").alias("s1"), pl.col("split").alias("s1_split")), on="s1", maintain_order="left")
matched=lab.filter(pl.col("s1_split")!="ENC").join(s23.select(pl.col("entity_id").alias("m"),"country"), on="m", maintain_order="left").select(
    pl.col("m").alias("entity_id"),"src","country","s1","s1_split")
pool=pl.concat([matched, unmatched.select("entity_id","src","country",pl.lit(None,dtype=pl.Utf8).alias("s1"),pl.lit(None,dtype=pl.Utf8).alias("s1_split"))])
pool=pool.with_row_index("qi").with_columns(pl.col("qi").cast(pl.Int32))
print("pool", pool.height, dict(pool.group_by("s1_split").len().iter_rows()))
s1t=s1raw.select("entity_id","country").with_row_index("di").with_columns(pl.col("di").cast(pl.Int32)).join(sp.select("entity_id","split"), on="entity_id", maintain_order="left")
# verify with v_scores
V=pl.read_parquet("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet")
q=V.select("qi","src","country","grp").unique("qi")
j=q.join(pool.select("qi",pl.col("src").alias("src_p"),pl.col("country").alias("c_p"),"s1_split","s1"), on="qi", how="left")
print("v qi", q.height, "src agree", (j["src"]==j["src_p"]).mean(), "country agree", (j["country"]==j["c_p"]).mean())
print(j.group_by("grp","s1_split").len())
# labels
L=V.join(pool.select("qi",pl.col("entity_id").alias("vid"),"s1"), on="qi").join(s1t.select("di",pl.col("entity_id").alias("s1id"),pl.col("split").alias("d_split")), on="di")
L=L.with_columns((pl.col("s1")==pl.col("s1id")).fill_null(False).cast(pl.Int8).alias("lab2"))
print("label agree", (L["label"]==L["lab2"]).mean(), "pos", L["label"].sum(), L["lab2"].sum())
print("HOLD rows: di split of true pairs", L.filter(pl.col("label")==1).group_by("d_split").len())
pool.write_parquet(f"{W}/pool_map.parquet"); s1t.write_parquet(f"{W}/s1train_map.parquet")
print("done", time.time()-T0)
