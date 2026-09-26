"""fr_recall: compare France selections A (w50 candidates) vs B (w50 U address block), same w50 scorer.
Proxy only (France has no labels): agreement with Anupam's 0.98186 file and with our 0.9812 file."""
import polars as pl

A = "/data/amlc"; OUT = "/data/amlc/exp26/fr_recall"


def sub(path, fr):
    d = pl.read_csv(path, separator="\t", quote_char=None, schema={"source1_entity_id": pl.String, "matched_entity_ids": pl.String})
    return (d.filter(pl.col("matched_entity_ids").is_not_null() & (pl.col("matched_entity_ids") != ""))
             .with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
             .select(pl.col("source1_entity_id").alias("s1_id"), pl.col("matched_entity_ids").alias("cand_id"))
             .filter(pl.col("cand_id") != "").unique().join(fr, on="s1_id", how="semi"))


fr = pl.read_parquet(f"{A}/frsyn/fr_t1.parquet", columns=["entity_id"]).rename({"entity_id": "s1_id"})
an = sub(f"{A}/cmp/anupam_0982.tsv", fr).with_columns(pl.lit(True).alias("an"))
ours = sub(f"{A}/cmp/pf/matching_results_ce_USIN_refFR.tsv", fr).with_columns(pl.lit(True).alias("ours"))
pa = pl.read_parquet(f"{OUT}/fr_ab/A/pair_probs.parquet").rename({"cal": "cal_A", "selected": "sel_A"}).select("s1_id", "cand_id", "cal_A", "sel_A")
pb = pl.read_parquet(f"{OUT}/fr_ab/B/pair_probs.parquet").rename({"cal": "cal_B", "selected": "sel_B"}).select("s1_id", "cand_id", "cal_B", "sel_B")
blk = pl.read_parquet(f"{OUT}/block_testFR_notin_w50.parquet", columns=["s1_id", "cand_id"]).with_columns(pl.lit(True).alias("blockonly"))
x = pb.join(pa, on=["s1_id", "cand_id"], how="left").join(blk, on=["s1_id", "cand_id"], how="left") \
      .join(an, on=["s1_id", "cand_id"], how="left").join(ours, on=["s1_id", "cand_id"], how="left") \
      .with_columns(pl.col("sel_A", "blockonly", "an", "ours").fill_null(False))
print(f"France S1 {fr.height:,}; A rows {pa.height:,} selected {pa['sel_A'].sum():,}; B rows {pb.height:,} selected {pb['sel_B'].sum():,}")
print("selection change table (sel_A, sel_B, blockonly) with agreement to Anupam / ours:")
print(x.group_by("sel_A", "sel_B", "blockonly").agg(pl.len(), pl.col("an").mean().alias("in_anupam"),
                                                   pl.col("ours").mean().alias("in_ours9812"),
                                                   pl.col("cal_B").mean().alias("mean_cal_B"))
      .filter(pl.col("sel_A") | pl.col("sel_B")).sort("sel_A", "sel_B", "blockonly"))
bo = x.filter(pl.col("blockonly"))
print(f"block-only rows {bo.height:,}: selected in B {bo['sel_B'].sum():,}; of these in Anupam {bo.filter(pl.col('sel_B'))['an'].sum():,}; "
      f"Anupam pairs among block-only rows {bo['an'].sum():,}, selected {bo.filter(pl.col('an'))['sel_B'].sum():,}")
for n, s in (("Anupam", an), ("ours9812", ours)):
    ta = x.filter(pl.col("sel_A")).join(s, on=["s1_id", "cand_id"], how="semi").height
    tb = x.filter(pl.col("sel_B")).join(s, on=["s1_id", "cand_id"], how="semi").height
    print(f"pairs agreeing with {n} ({s.height:,} France pairs): A {ta:,}  B {tb:,}  (+{tb - ta:,})")
