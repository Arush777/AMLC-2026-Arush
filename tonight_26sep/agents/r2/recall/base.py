# Compact per-split record tables for the recall keys (int ids, needed fields only). Cached under work/.
import os, polars as pl
W = "/home/arush/amlc_ws"
R = f"{W}/agents/r2/recall"
CS = f"{W}/agents/ideas/candidates_scratch"
def s1i(c="entity_id"):
    return pl.col(c).str.slice(3).cast(pl.Int64)
def vi(c="entity_id"):  # S2-123 -> 2e10+123 ; S3-123 -> 3e10+123
    return pl.col(c).str.slice(1, 1).cast(pl.Int64) * 10_000_000_000 + pl.col(c).str.slice(3).cast(pl.Int64)
def v2str(c="v"):
    return pl.concat_str([pl.lit("S"), (pl.col(c) // 10_000_000_000).cast(pl.Utf8), pl.lit("-"), (pl.col(c) % 10_000_000_000).cast(pl.Utf8)])
def s12str(c="s1"):
    return pl.concat_str([pl.lit("S1-"), pl.col(c).cast(pl.Utf8)])
nz = lambda c: pl.col(c).is_not_null() & (pl.col(c).str.len_chars() > 0)
def _cols(is_s1):
    ct = pl.col("name_core").fill_null("").str.split(" ").list.eval(pl.element().filter(pl.element().str.len_chars() > 0))
    return [(s1i() if is_s1 else vi()).alias("s1" if is_s1 else "v"), "country", pl.col("name_core").fill_null("").alias("core"), ct.alias("ct"),
            pl.col("name_spaceless").fill_null("").alias("sp"), pl.col("name_is_domain_form").alias("dom"), pl.col("name_has_indic_script").alias("indic"),
            (pl.col("raw_address").fill_null("").str.strip_chars().str.len_chars() == 0).alias("aempty"),
            pl.col("addr_city").fill_null("").alias("city"), pl.col("addr_street").fill_null("").alias("street"),
            pl.col("addr_street_number").fill_null("").alias("num"), pl.col("addr_state").fill_null("").alias("state"),
            pl.col("raw_name").alias("rname"), pl.col("raw_address").alias("raddr"),
            pl.when(nz("addr_street_number") & nz("addr_street") & nz("addr_city"))
              .then(pl.concat_str([pl.col("country"), pl.col("addr_city"), pl.col("addr_street"), pl.col("addr_street_number")], separator="|")).alias("key")]
def tables(split):
    """returns (S1 df, vendor df) for split in {train,test}; cached."""
    p1, pv = f"{R}/work/{split}_s1.parquet", f"{R}/work/{split}_v.parquet"
    if not (os.path.exists(p1) and os.path.exists(pv)):
        a, b, c = ("s1", "s2", "s3") if split == "train" else ("t1", "t2", "t3")
        pl.scan_parquet(f"{W}/f2/norm_v2/{a}.parquet").select(_cols(True)).collect().write_parquet(p1)
        pl.concat([pl.scan_parquet(f"{W}/f2/norm_v2/{x}.parquet").select(_cols(False)).collect() for x in (b, c)]).write_parquet(pv)
    return pl.read_parquet(p1), pl.read_parquet(pv)
def cands(split):
    return pl.scan_parquet(f"{CS}/{'tr' if split == 'train' else 'te'}_w50.parquet").select("s1", "v")
def gt():
    return pl.read_parquet(f"{CS}/gt_pairs_int.parquet").select("s1", "v")
