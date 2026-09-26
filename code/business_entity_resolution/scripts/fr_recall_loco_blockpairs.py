"""fr_recall: how the LOCO model (stock U block, encoder-free) scores the block-only candidates of the held-out
country: true vs false block-only pairs, calibrated probability and selection proxy (cal >= 0.5)."""
import sys

import polars as pl

OUT = "/data/amlc/exp26/fr_recall"; C = sys.argv[1]
o = pl.read_parquet(f"{OUT}/loco_V1addr_{C}/oof.parquet")
print(o.schema, o.height, o.group_by("fold").len().sort("fold").rows())
bo = pl.read_parquet(f"{OUT}/train_cands_stock_addr.parquet.blockonly_scored.parquet", columns=["s1_id", "cand_id", "country"])
x = o.join(bo.select("s1_id", "cand_id", pl.lit(True).alias("blockonly")), on=["s1_id", "cand_id"], how="left") \
     .with_columns(pl.col("blockonly").fill_null(False), pl.when(pl.col("fold") < 0).then(pl.lit(f"heldout_{C}"))
                   .otherwise(pl.lit("train_oof")).alias("part"))
for c in ("cal",):
    if c in x.columns:
        print(x.group_by("part", "blockonly", "label").agg(pl.len(), pl.col(c).mean().alias(f"mean_{c}"),
                                                   (pl.col(c) >= 0.5).mean().alias(f"{c}>=0.5")).sort("part", "blockonly", "label"))
