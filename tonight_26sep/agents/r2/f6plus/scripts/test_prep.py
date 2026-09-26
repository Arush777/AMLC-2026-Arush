"""Test-side CE feature table for all 26.7M F6 test candidate pairs (+ F6 accepted flag). Order = test_ce.parquet row order."""
import polars as pl, numpy as np, glob, time
T0 = time.time(); M = "/home/arush/amlc_ws/f6/models"; W = "/home/arush/amlc_ws/agents/r2/f6plus/work"
X = pl.read_parquet(f"{M}/reranker_bgerr_full/test_ce.parquet").rename({"ce": "ce2"})
for nm, d in (("ce3", "reranker_e5b_name"), ("ce4", "reranker_e5b_addr")):
    c = pl.read_parquet(f"{M}/{d}/test_ce.parquet")
    assert (c["qi"] == X["qi"]).all() and (c["di"] == X["di"]).all()
    X = X.with_columns(c["ce"].alias(nm))
fs = sorted(glob.glob(f"{M}/v1_ce_e5-small/scores/test_q.*-of-4.npy"), key=lambda f: int(f.split(".")[-2].split("-")[0]))
v1 = np.concatenate([np.load(f) for f in fs]).astype(np.float32); assert len(v1) == X.height
X = X.with_columns(pl.Series("ce", v1))
for nm in ("ce", "ce2", "ce3", "ce4"):
    X = X.with_columns(pl.col(nm).rank("ordinal", descending=True).over("qi").cast(pl.Int16).alias(f"{nm}_rank"),
                       (pl.col(nm).max().over("qi") - pl.col(nm)).alias(f"{nm}_gap"),
                       (pl.col(nm).exp() / (pl.col(nm).exp().sum().over("qi") + 1.0)).alias(f"{nm}_pnull"))
q = pl.read_parquet(f"{W}/test_qmap.parquet").select("qi", "src", "country")
X = X.join(q, on="qi", how="left")
S = pl.read_parquet(f"{W}/f6_sub_pairs.parquet").select("qi", "di", pl.lit(1, pl.Int8).alias("f6acc"))
X = X.join(S, on=["qi", "di"], how="left").with_columns(pl.col("f6acc").fill_null(0))
X = X.with_columns(pl.len().over("qi").alias("ncand"))
print(X.group_by("country").agg(pl.len(), pl.col("f6acc").sum(), pl.col("qi").n_unique().alias("recs")))
X.write_parquet(f"{W}/test_ce_all.parquet")
print("done", time.time() - T0)
