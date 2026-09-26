# Split key-A pairs by how close the vendor's single token is to the S1's own name (typo-decoy vs pure invented rename).
import sys, polars as pl
from rapidfuzz import fuzz
from base import *
def add_sim(A, split):
    s1, _ = tables(split)
    x = A.join(s1.select("s1", c1="core", ct1="ct"), on="s1", how="left")
    def sim(r):
        v = (r["core"] or "").replace(" ", ""); toks = r["ct1"] or []
        a = max([fuzz.ratio(v, t) for t in toks] + [0.0]); b = fuzz.ratio(v, (r["c1"] or "").replace(" ", ""))
        return max(a, b)
    return x.with_columns(sim=pl.struct("core", "c1", "ct1").map_elements(sim, return_dtype=pl.Float64)).drop("c1", "ct1")
if __name__ == "__main__":
    for split in ["train", "test"]:
        A = pl.read_parquet(f"{R}/work/keyA_{split}_af.parquet").filter((pl.col("ntok") == 1) & pl.col("num_sub"))
        A = add_sim(A, split); A.write_parquet(f"{R}/work/keyA_{split}_sim.parquet")
        b = pl.col("sim").cut([50, 60, 70, 80], left_closed=True).alias("simbin")
        aggs = [pl.len().alias("n"), (~pl.col("inw")).sum().alias("n_out")]
        if split == "train":
            aggs += [pl.col("lab").mean().alias("P_all"), pl.col("lab").filter(pl.col("inw")).mean().alias("P_in"), pl.col("lab").filter(~pl.col("inw")).mean().alias("P_out")]
        pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(200)
        print(split); print(A.group_by("country", b).agg(aggs).sort("country", "simbin"))
