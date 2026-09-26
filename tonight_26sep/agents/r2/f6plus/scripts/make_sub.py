"""Full matching_results.tsv = F6's submitted rows with US/IN (and optionally France) replaced by our decision sets. Same S1 order as F6's file.
usage: make_sub.py <out.tsv> <usin_decisions.parquet|-> [<fr_decisions.parquet|->]"""
import sys, subprocess, polars as pl
out, usin, fr = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "-")
F6 = pl.read_csv("/home/arush/amlc_ws/amlc-scored/AMLC_F6_matching_results.tsv", separator="\t", infer_schema=False, quote_char=None).with_columns(pl.col("matched_entity_ids").fill_null(""))
t1 = pl.read_csv("/home/arush/amlc_ws/raw/dataset/test/test_source1.tsv", separator="\t", infer_schema=False, quote_char=None).select(pl.col("entity_id").alias("source1_entity_id"), "country")
F6 = F6.join(t1, on="source1_entity_id", how="left", maintain_order="left")
rep = []
if usin != "-": rep.append((pl.read_parquet(usin), ["US", "India"]))
if fr != "-": rep.append((pl.read_parquet(fr), ["France"]))
for D, cs in rep:
    agg = D.group_by("s1_id").agg(pl.col("cand_id").sort().str.join(",").alias("new")).rename({"s1_id": "source1_entity_id"})
    F6 = F6.join(agg, on="source1_entity_id", how="left", maintain_order="left").with_columns(
        pl.when(pl.col("country").is_in(cs)).then(pl.col("new").fill_null("")).otherwise(pl.col("matched_entity_ids")).alias("matched_entity_ids")).drop("new")
F6.select("source1_entity_id", "matched_entity_ids").write_csv(out, separator="\t", quote_style="never")
n = F6.with_columns(pl.col("matched_entity_ids").str.split(",").list.eval(pl.element().filter(pl.element() != "")).list.len().alias("k"))
print(n.group_by("country").agg(pl.len().alias("s1"), pl.col("k").sum().alias("pairs"), (pl.col("k") == 0).mean().alias("empty")).sort("country"))
r = subprocess.run(["python3", "/home/arush/amlc_ws/raw/utils/validate_submission.py", "--matching", out, "--test-dir", "/home/arush/amlc_ws/raw/dataset/test", "--check-ids"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-500:]); print("VALIDATOR_RC", r.returncode)
