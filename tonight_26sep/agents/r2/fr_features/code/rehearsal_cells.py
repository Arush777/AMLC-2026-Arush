"""Labelled cell table on the India rehearsal: A1 same-number pairs by (#added,#dropped) x added-word role class."""
import sys, polars as pl
oof = sys.argv[1]
D = pl.read_parquet("work/desc_qindia.parquet", columns=["s1_id", "cand_id", "country_1", "dno", "near", "add", "drop", "aempty_2"])
R = pl.read_parquet("work/roles_qindia.parquet").filter(pl.col("kind") == "add").select("country", "t", "score")
O = pl.read_parquet(oof, columns=["s1_id", "cand_id", "label", "cal", "fold"])
X = D.join(O, on=["s1_id", "cand_id"])
e = (X.select("s1_id", "cand_id", pl.col("country_1").alias("country"), "add").explode("add").rename({"add": "t"})
     .join(R, on=["country", "t"], how="left").group_by("s1_id", "cand_id").agg(smax=pl.col("score").max()))
X = X.join(e, on=["s1_id", "cand_id"], how="left").with_columns(na=pl.col("add").list.len(), nd=pl.col("drop").list.len())
w = (pl.when(pl.col("na") == 0).then(pl.lit("w0")).when(pl.col("smax") >= 3.5).then(pl.lit("w4 decoy"))
     .when(pl.col("smax") >= 2.0).then(pl.lit("w3 dual")).when(pl.col("smax").is_null()).then(pl.lit("w? unsc"))
     .when(pl.col("smax") <= -0.5).then(pl.lit("w1 noise")).otherwise(pl.lit("w2 neutral")))
X = X.with_columns(w.alias("w"))
pl.Config(tbl_rows=80, tbl_width_chars=200)
for c in ["india", "us"]:
    A = X.filter((pl.col("country_1") == c) & pl.col("near") & (pl.col("dno") == 0) & ~pl.col("aempty_2"))
    print(c, "A1 same-number: by (na,nd,w): n, P(true), accepted(cal>.5), TP-missed")
    print(A.group_by(pl.col("na").clip(upper_bound=2), pl.col("nd").clip(upper_bound=2), "w").agg(
        pl.len(), pl.col("label").mean().round(3).alias("Ptrue"), (pl.col("cal") > 0.5).mean().round(3).alias("acc"),
        ((pl.col("label") == 1) & (pl.col("cal") <= 0.5)).sum().alias("FN"), ((pl.col("label") == 0) & (pl.col("cal") > 0.5)).sum().alias("FP"))
        .filter(pl.col("len") >= 200).sort("na", "nd", "w"))
