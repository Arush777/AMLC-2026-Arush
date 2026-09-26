# Attach address-consistency features to a pair table (s1, v): numeric-token sets and address token overlap.
import polars as pl
from base import *
def _nums(c):  # numeric tokens of the raw address, leading zeros stripped
    return pl.col(c).fill_null("").str.extract_all(r"\d+").list.eval(pl.element().str.strip_chars_start("0")).list.eval(pl.element().filter(pl.element() != "")).list.unique()
def attach(P, split):
    a, b, c = ("s1", "s2", "s3") if split == "train" else ("t1", "t2", "t3")
    ids1 = P.select("s1").unique(); idsv = P.select("v").unique()
    A1 = pl.scan_parquet(f"{W}/f2/norm_v2/{a}.parquet").select(s1=s1i(), n1=_nums("raw_address"), at1=pl.col("addr_tokens"), st1=pl.col("addr_state")).join(ids1.lazy(), on="s1").collect()
    AV = pl.concat([pl.scan_parquet(f"{W}/f2/norm_v2/{x}.parquet").select(v=vi(), nv_=_nums("raw_address"), atv=pl.col("addr_tokens"), stv=pl.col("addr_state")).join(idsv.lazy(), on="v").collect() for x in (b, c)])
    P = P.join(A1, on="s1", how="left").join(AV, on="v", how="left")
    return P.with_columns(
        num_sub=(pl.col("nv_").list.set_difference(pl.col("n1")).list.len() == 0),          # vendor numbers subset of S1 numbers
        num_eq=(pl.col("nv_").list.set_difference(pl.col("n1")).list.len() == 0) & (pl.col("n1").list.set_difference(pl.col("nv_")).list.len() == 0),
        n_extra_v=pl.col("nv_").list.set_difference(pl.col("n1")).list.len(),
        atok_j=(pl.col("at1").list.set_intersection(pl.col("atv")).list.len() / pl.col("at1").list.set_union(pl.col("atv")).list.len().clip(1, None)),
        atok_cov1=(pl.col("at1").list.set_intersection(pl.col("atv")).list.len() / pl.col("at1").list.len().clip(1, None)),
    ).drop("n1", "nv_", "at1", "atv")
