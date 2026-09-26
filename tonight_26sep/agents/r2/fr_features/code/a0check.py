"""Labelled check on France-route OOF (US/IN): empty-address vendors by S1 name multiplicity m (raw count within country)."""
import sys, polars as pl
W = "/home/arush/amlc_ws"
O = pl.read_parquet(sys.argv[1], columns=["s1_id", "cand_id", "label", "cal"])
cols = ["entity_id", "country", "name_core", "raw_address"]
S = pl.scan_parquet(f"{W}/f2/norm_v2/s1.parquet").select(cols).collect()
m = S.group_by("country", "name_core").len().rename({"len": "m"})
S = S.join(m, on=["country", "name_core"])
V = pl.concat([pl.scan_parquet(f"{W}/f2/norm_v2/{t}.parquet").select(cols) for t in ["s2", "s3"]]).join(
    O.select(pl.col("cand_id").alias("entity_id")).unique().lazy(), on="entity_id", how="semi").collect()
X = (O.join(S.select(pl.col("entity_id").alias("s1_id"), "country", pl.col("name_core").alias("c1"), "m"), on="s1_id")
     .join(V.select(pl.col("entity_id").alias("cand_id"), pl.col("name_core").alias("c2"), pl.col("raw_address").alias("a2")), on="cand_id"))
X = X.filter(pl.col("a2").fill_null("").str.strip_chars() == "")
print("empty-address candidates:", X.height, "P(true)", round(X["label"].mean(), 4))
print(X.with_columns((pl.col("c1") == pl.col("c2")).alias("exact")).group_by("country", "exact", pl.col("m").clip(upper_bound=4)).agg(
    pl.len(), pl.col("label").mean().round(3).alias("Ptrue"), (pl.col("cal") > 0.5).mean().round(3).alias("acc"),
    ((pl.col("label") == 1) & (pl.col("cal") <= 0.5)).sum().alias("FN")).sort("country", "exact", "m").rows())
