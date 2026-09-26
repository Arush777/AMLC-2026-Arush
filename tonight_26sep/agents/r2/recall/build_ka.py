# Full submission TSV = base submission (heur/subs) with France rows += key-A additions (out/adds_<base>_<variant>.parquet).
# Additions were already filtered against the base France set (vendor not used, cap 11); re-checked here. US/IN rows untouched.
import sys, polars as pl
from base import *
base, variant = sys.argv[1], sys.argv[2]
src = f"{W}/heur/subs/matching_results_{base}.tsv"; out = f"{R}/out/matching_results_{base}_KA{'' if variant == 'all_nonselected' else '_out'}.tsv"
b = pl.read_csv(src, separator="\t", quote_char=None, infer_schema=False).with_columns(pl.col("matched_entity_ids").fill_null(""))
fr = pl.read_parquet(f"{W}/f2/data/t1_france.parquet").select(s1_id="entity_id")
add = pl.read_parquet(f"{R}/out/adds_{base}_{variant}.parquet").select("s1_id", "cand_id")
cur = b.join(fr, left_on="source1_entity_id", right_on="s1_id", how="semi").filter(pl.col("matched_entity_ids") != "") \
       .select(s1_id="source1_entity_id", cand_id=pl.col("matched_entity_ids").str.split(",")).explode("cand_id")
assert add.join(cur.select("cand_id"), on="cand_id", how="semi").height == 0, "addition vendor already used"
new = pl.concat([cur, add])
assert new["cand_id"].n_unique() == new.height, "one parent per vendor violated"
assert new.group_by("s1_id").len()["len"].max() <= 11, "cap 11 violated"
agg = new.group_by("s1_id").agg(m=pl.col("cand_id").sort().str.join(","))
o = b.join(agg, left_on="source1_entity_id", right_on="s1_id", how="left", maintain_order="left").with_columns(
    matched_entity_ids=pl.when(pl.col("source1_entity_id").is_in(fr["s1_id"].implode())).then(pl.col("m").fill_null("")).otherwise(pl.col("matched_entity_ids"))).select("source1_entity_id", "matched_entity_ids")
assert o.height == 1_732_544 and o["source1_entity_id"].n_unique() == 1_732_544
chk = o.join(b, on="source1_entity_id", suffix="_b").filter(~pl.col("source1_entity_id").is_in(fr["s1_id"].implode()) & (pl.col("matched_entity_ids") != pl.col("matched_entity_ids_b")))
assert chk.height == 0, "US/IN rows changed"
o.write_csv(out, separator="\t", quote_style="never")
print(f"{out}: France pairs {cur.height:,} -> {new.height:,} (+{add.height:,}); France pairs/S1 {new.height / fr.height:.3f}")
