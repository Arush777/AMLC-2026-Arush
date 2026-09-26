"""India rehearsal: where does variant B differ from base A (labelled)? cal>0.5 flips by cell."""
import sys, polars as pl
SET = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
A = pl.read_parquet(sys.argv[1], columns=["s1_id", "cand_id", "label", "cal", "fold"]).filter(pl.col("fold") == -1)
B = pl.read_parquet(sys.argv[2], columns=["s1_id", "cand_id", "cal", "fold"]).filter(pl.col("fold") == -1).rename({"cal": "cal_b"}).drop("fold")
D = pl.read_parquet("work/desc_qindia.parquet", columns=["s1_id", "cand_id", "dno", "near", "add", "drop", "aempty_2"])
R = pl.read_parquet("work/roles_qindia.parquet").filter((pl.col("kind") == "add") & (pl.col("country") == "india")).select("t", "score")
X = A.join(B, on=["s1_id", "cand_id"]).join(D, on=["s1_id", "cand_id"], how="left")
e = X.select("s1_id", "cand_id", "add").explode("add").rename({"add": "t"}).join(R, on="t", how="left").group_by("s1_id", "cand_id").agg(smax=pl.col("score").max())
X = X.join(e, on=["s1_id", "cand_id"], how="left")
a = (pl.when(pl.col("aempty_2")).then(pl.lit("A0 empty")).when(pl.col("near") & (pl.col("dno") == 0)).then(pl.lit("A1 same"))
     .when(pl.col("near") & pl.col("dno").is_in(SET)).then(pl.lit("A2 +k")).when(pl.col("near") & pl.col("dno").is_in([-k for k in SET])).then(pl.lit("A2 -k"))
     .when(pl.col("near")).then(pl.lit("A2 other")).otherwise(pl.lit("A5 not near")))
w = (pl.when(pl.col("add").list.len() == 0).then(pl.lit("w0")).when(pl.col("smax") >= 3.5).then(pl.lit("w4 decoy"))
     .when(pl.col("smax") >= 2.0).then(pl.lit("w3 dual")).when(pl.col("smax").is_null()).then(pl.lit("w? unsc"))
     .when(pl.col("smax") <= -0.5).then(pl.lit("w1 noise")).otherwise(pl.lit("w2 neutral")))
X = X.with_columns(a.alias("a"), w.alias("w"), (pl.col("cal") > 0.5).alias("pa"), (pl.col("cal_b") > 0.5).alias("pb"))
g = X.group_by("a", "w").agg(pl.len().alias("n"), pl.col("label").sum().alias("true"),
    (pl.col("pa") & (pl.col("label") == 1)).sum().alias("TP_a"), (pl.col("pb") & (pl.col("label") == 1)).sum().alias("TP_b"),
    (pl.col("pa") & (pl.col("label") == 0)).sum().alias("FP_a"), (pl.col("pb") & (pl.col("label") == 0)).sum().alias("FP_b"))
g = g.with_columns((pl.col("TP_b") - pl.col("TP_a")).alias("dTP"), (pl.col("FP_b") - pl.col("FP_a")).alias("dFP")).sort("a", "w")
pl.Config(tbl_rows=60, tbl_width_chars=200)
print(g.filter((pl.col("dTP").abs() + pl.col("dFP").abs()) >= 10))
print("total dTP", g["dTP"].sum(), "dFP", g["dFP"].sum())
