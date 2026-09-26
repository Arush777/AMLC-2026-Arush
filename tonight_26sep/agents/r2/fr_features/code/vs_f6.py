"""Compare France selections of our pair_probs files with a submission TSV (e.g. F6-based France), by cell."""
import sys, polars as pl
SET = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
W = "/home/arush/amlc_ws"
tsv = sys.argv[1]
files = [a.split("=", 1) for a in sys.argv[2:]]
fr = pl.read_parquet(f"{W}/f2/data/t1_france.parquet").select(pl.col(pl.read_parquet(f"{W}/f2/data/t1_france.parquet").columns[0]).alias("s1_id"))
T = pl.read_csv(tsv, separator="\t", infer_schema_length=0).rename({"source1_entity_id": "s1_id", "matched_entity_ids": "m"})
T = T.join(fr, on="s1_id", how="semi").with_columns(pl.col("m").fill_null("").str.split(",")).explode("m").filter(pl.col("m") != "").rename({"m": "cand_id"}).with_columns(pl.lit(True).alias("f6"))
print(f"{tsv.split('/')[-1]}: France pairs {T.height:,} ({T.height / fr.height:.4f}/S1)")
D = pl.read_parquet("work/desc_fr_test.parquet", columns=["s1_id", "cand_id", "dno", "near", "add", "drop", "aempty_2", "core_1", "core_2"])
m = D.select("s1_id", "core_1").unique().group_by("core_1").len().rename({"len": "m"})
D = D.join(m, on="core_1", how="left").join(T, on=["s1_id", "cand_id"], how="left").with_columns(pl.col("f6").fill_null(False))
print(f"F6-file pairs outside our candidate table: {T.height - D['f6'].sum():,}")
acell = (pl.when(pl.col("aempty_2")).then(pl.when((pl.col("core_1") == pl.col("core_2")) & (pl.col("m") == 1)).then(pl.lit("A0 uniq-exact")).otherwise(pl.lit("A0 other")))
         .when(pl.col("near") & (pl.col("dno") == 0)).then(pl.when(pl.col("add").list.len() + pl.col("drop").list.len() == 0).then(pl.lit("A1 same, same tokens")).otherwise(pl.lit("A1 same, tokens differ")))
         .when(pl.col("near") & pl.col("dno").is_in(SET)).then(pl.lit("A2 +k"))
         .when(pl.col("near") & pl.col("dno").is_in([-k for k in SET])).then(pl.lit("A2 -k"))
         .when(pl.col("near")).then(pl.lit("A2 other")).otherwise(pl.lit("A5 not near")))
D = D.with_columns(acell.alias("a"))
for name, p in files:
    P = pl.read_parquet(p, columns=["s1_id", "cand_id", "selected"])
    X = D.join(P, on=["s1_id", "cand_id"])
    print(f"== {name}: selected {X['selected'].sum():,}; agree with F6-file on {((X['selected'] == X['f6'])).mean():.5f} of rows; "
          f"both {(X['selected'] & X['f6']).sum():,}, ours-only {(X['selected'] & ~X['f6']).sum():,}, F6-only {(~X['selected'] & X['f6']).sum():,}")
    print(X.group_by("a").agg(pl.len().alias("n"), pl.col("f6").sum().alias("F6"), pl.col("selected").sum().alias(name),
          (pl.col("selected") & ~pl.col("f6")).sum().alias("ours_only"), (~pl.col("selected") & pl.col("f6")).sum().alias("F6_only")).sort("a"))
