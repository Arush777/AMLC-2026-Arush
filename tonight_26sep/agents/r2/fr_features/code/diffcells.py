"""Where do two France pair_probs files differ? Selected-pair flips by address cell x (#added,#dropped) x role class."""
import sys, polars as pl
SET = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
a_name, a_path = sys.argv[1].split("=", 1)
b_name, b_path = sys.argv[2].split("=", 1)
D = pl.read_parquet("work/desc_fr_test.parquet", columns=["s1_id", "cand_id", "dno", "near", "add", "drop", "aempty_2", "core_1", "core_2"])
R = pl.read_parquet("work/roles_fr_test.parquet").filter(pl.col("kind") == "add").select("t", "score")
m = D.select("s1_id", "core_1").unique().group_by("core_1").len().rename({"len": "m"})
e = (D.select("s1_id", "cand_id", "add").explode("add").rename({"add": "t"}).join(R, on="t", how="left")
     .group_by("s1_id", "cand_id").agg(smax=pl.col("score").max()))
A = pl.read_parquet(a_path, columns=["s1_id", "cand_id", "cal", "selected"]).rename({"cal": "cal_a", "selected": "sel_a"})
B = pl.read_parquet(b_path, columns=["s1_id", "cand_id", "cal", "selected"]).rename({"cal": "cal_b", "selected": "sel_b"})
X = D.join(A, on=["s1_id", "cand_id"]).join(B, on=["s1_id", "cand_id"]).join(e, on=["s1_id", "cand_id"], how="left").join(m, on="core_1", how="left")
acell = (pl.when(pl.col("aempty_2")).then(pl.when((pl.col("core_1") == pl.col("core_2")) & (pl.col("m") == 1)).then(pl.lit("A0 uniq-exact")).otherwise(pl.lit("A0 other")))
         .when(pl.col("near") & (pl.col("dno") == 0)).then(pl.lit("A1 same"))
         .when(pl.col("near") & pl.col("dno").is_in(SET)).then(pl.lit("A2 +k"))
         .when(pl.col("near") & pl.col("dno").is_in([-k for k in SET])).then(pl.lit("A2 -k"))
         .when(pl.col("near")).then(pl.lit("A2 other"))
         .otherwise(pl.lit("A5 not near")))
w = (pl.when(pl.col("add").list.len() == 0).then(pl.lit("w0")).when(pl.col("smax") >= 3.5).then(pl.lit("w4 decoy"))
     .when(pl.col("smax") >= 2.0).then(pl.lit("w3 dual")).when(pl.col("smax").is_null()).then(pl.lit("w? unsc"))
     .when(pl.col("smax") <= -0.5).then(pl.lit("w1 noise")).otherwise(pl.lit("w2 neutral")))
X = X.with_columns(acell.alias("a"), w.alias("w"), pl.col("add").list.len().clip(upper_bound=2).alias("na"),
                   pl.col("drop").list.len().clip(upper_bound=2).alias("nd"))
print(f"selected: {a_name} {X['sel_a'].sum():,}  {b_name} {X['sel_b'].sum():,}  both {(X['sel_a'] & X['sel_b']).sum():,}")
g = X.group_by("a", "na", "nd", "w").agg(pl.len().alias("n"), pl.col("sel_a").sum().alias(f"sel_{a_name}"), pl.col("sel_b").sum().alias(f"sel_{b_name}"),
    (pl.col("sel_b") & ~pl.col("sel_a")).sum().alias("gained"), (pl.col("sel_a") & ~pl.col("sel_b")).sum().alias("lost"))
g = g.with_columns((pl.col("gained") + pl.col("lost")).alias("flips")).filter(pl.col("flips") >= 50).sort("flips", descending=True)
pl.Config(tbl_rows=60, tbl_width_chars=220)
print(g.head(40))
print("totals by address cell:")
print(X.group_by("a").agg(pl.len().alias("n"), pl.col("sel_a").sum().alias(f"sel_{a_name}"), pl.col("sel_b").sum().alias(f"sel_{b_name}"),
      (pl.col("sel_b") & ~pl.col("sel_a")).sum().alias("gained"), (pl.col("sel_a") & ~pl.col("sel_b")).sum().alias("lost")).sort("a"))
