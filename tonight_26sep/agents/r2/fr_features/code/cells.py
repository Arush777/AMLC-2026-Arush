"""Acceptance by (address cell x added-word role class) for France pair_probs files (label-free)."""
import sys, polars as pl
SET = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
desc, roles = sys.argv[1], sys.argv[2]
files = [a.split("=", 1) for a in sys.argv[3:]]
D = pl.read_parquet(desc, columns=["s1_id", "cand_id", "dno", "near", "add", "drop", "aempty_2", "core_1", "core_2"])
R = pl.read_parquet(roles).filter(pl.col("kind") == "add").select("t", "score")
m = D.select("s1_id", "core_1").unique().group_by("core_1").len().rename({"len": "m"})
e = (D.select("s1_id", "cand_id", "add").explode("add").rename({"add": "t"}).join(R, on="t", how="left")
     .group_by("s1_id", "cand_id").agg(smax=pl.col("score").max(), smin=pl.col("score").min(), nadd=pl.col("t").drop_nulls().len()))
D = D.join(e, on=["s1_id", "cand_id"], how="left").join(m, on="core_1", how="left")
acell = (pl.when(pl.col("aempty_2")).then(pl.lit("A0 empty"))
         .when(pl.col("near") & (pl.col("dno") == 0)).then(pl.lit("A1 same no"))
         .when(pl.col("near") & pl.col("dno").is_in(SET)).then(pl.lit("A2+ +k"))
         .when(pl.col("near") & pl.col("dno").is_in([-k for k in SET])).then(pl.lit("A2- -k"))
         .when(pl.col("near")).then(pl.lit("A2o other"))
         .otherwise(pl.lit("A5 not near")))
wcell = (pl.when(pl.col("nadd").fill_null(0) == 0).then(pl.lit("w0 none"))
         .when(pl.col("smax") >= 3.5).then(pl.lit("w4 decoy"))
         .when(pl.col("smax") >= 2.0).then(pl.lit("w3 dual"))
         .when(pl.col("smax").is_null()).then(pl.lit("w? unscored"))
         .when(pl.col("smax") <= -0.5).then(pl.lit("w1 noise"))
         .otherwise(pl.lit("w2 neutral")))
D = D.with_columns(acell.alias("a"), wcell.alias("w"), (pl.col("drop").list.len() > 0).alias("hasdrop"))
out = None
for name, p in files:
    P = pl.read_parquet(p, columns=["s1_id", "cand_id", "cal", "selected"])
    X = D.join(P, on=["s1_id", "cand_id"], how="inner")
    g = X.group_by("a", "w").agg(pl.len().alias("n"), pl.col("selected").sum().alias(f"sel_{name}"))
    out = g if out is None else out.join(g.drop("n"), on=["a", "w"], how="full", coalesce=True)
    ua = X.filter(pl.col("aempty_2") & (pl.col("core_1") == pl.col("core_2")))
    print(name, "A0 exact-core by m:", ua.group_by(pl.col("m").clip(upper_bound=4)).agg(pl.len(), pl.col("selected").mean()).sort("m").rows())
pl.Config(tbl_rows=60, tbl_width_chars=200)
for name, _ in files:
    out = out.with_columns((pl.col(f"sel_{name}") / pl.col("n")).round(4).alias(f"acc_{name}"))
print(out.sort("a", "w"))
