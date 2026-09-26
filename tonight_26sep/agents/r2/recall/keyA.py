# Key A: rename at a unique exact address. Vendor name all-OOV (tokens absent from the country's S1 name vocabulary),
# not domain-form, not Indic script; vendor exact address key (country|city|street|number) == that of exactly ONE S1.
import sys, time, polars as pl
from base import *
t0 = time.time()
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(260); pl.Config.set_tbl_rows(80)
def build(split):
    s1, V = tables(split)
    vocab = s1.select("country", tok=pl.col("ct")).explode("tok").drop_nulls().unique().with_columns(inv=pl.lit(True))
    vt = V.select("v", "country", tok=pl.col("ct")).explode("tok").drop_nulls().join(vocab, on=["country", "tok"], how="left")
    oov = vt.group_by("v").agg(oov=pl.col("inv").is_null().all(), ntok=pl.len())
    V = V.join(oov, on="v", how="left").with_columns(pl.col("oov").fill_null(False), pl.col("ntok").fill_null(0))
    nk1 = s1.filter(pl.col("key").is_not_null()).group_by("key").agg(n1=pl.len(), s1=pl.col("s1").first())
    Vk = V.filter(pl.col("key").is_not_null())
    nkv = Vk.group_by("key").agg(nv=pl.len(), nv_oov=(pl.col("oov") & ~pl.col("dom") & ~pl.col("indic")).sum())
    A = Vk.filter(pl.col("oov") & ~pl.col("dom") & ~pl.col("indic")).join(nk1.filter(pl.col("n1") == 1), on="key").join(nkv, on="key")
    A = A.select("s1", "v", "country", "ntok", "nv", "nv_oov", "core", "rname", "raddr")
    C = cands(split).with_columns(inw=pl.lit(True)).collect()
    A = A.join(C, on=["s1", "v"], how="left").with_columns(pl.col("inw").fill_null(False))
    # other w50 candidates of this vendor (any S1) -> is the vendor already retrieved elsewhere?
    vc = C.join(A.select("v").unique(), on="v").group_by("v").agg(v_ncand=pl.len())
    A = A.join(vc, on="v", how="left").with_columns(pl.col("v_ncand").fill_null(0))
    return A, s1
if __name__ == "__main__":
    for split in sys.argv[1:]:
        A, s1 = build(split)
        nS1 = s1.group_by("country").agg(nS1=pl.len())
        if split == "train":
            g = gt()
            A = A.join(g.with_columns(lab=pl.lit(1)), on=["s1", "v"], how="left").with_columns(pl.col("lab").fill_null(0))
            par = g.rename({"s1": "par"}).join(A.select("v").unique(), on="v")
            A = A.join(par, on="v", how="left")
        A.write_parquet(f"{R}/work/keyA_{split}.parquet")
        aggs = [pl.len().alias("n"), (~pl.col("inw")).sum().alias("n_out_w50"), pl.col("inw").mean().alias("cov_w50")]
        if split == "train":
            aggs += [pl.col("lab").mean().alias("P_all"), pl.col("lab").filter(~pl.col("inw")).mean().alias("P_out"),
                     pl.col("lab").filter(~pl.col("inw")).sum().alias("tp_out"),
                     (pl.col("par").is_null() & (pl.col("lab") == 0)).filter(~pl.col("inw")).mean().alias("fp_orphan_share_out")]
        print(f"== [{split}] key A pairs by country"); print(A.group_by("country").agg(aggs).join(nS1, on="country").with_columns(out_per_1kS1=1000 * pl.col("n_out_w50") / pl.col("nS1")).sort("country"))
        for c in ["ntok", "nv_oov", "nv"]:
            print(f"-- by {c}"); print(A.group_by("country", pl.col(c).clip(0, 4)).agg(aggs).sort("country", c))
        print(f"-- by v_ncand (w50 candidates of the vendor, any S1), outside-w50 pairs only")
        print(A.filter(~pl.col("inw")).group_by("country", pl.col("v_ncand").clip(0, 3)).agg(aggs).sort("country", "v_ncand"))
    print(round(time.time() - t0, 1), "s")
