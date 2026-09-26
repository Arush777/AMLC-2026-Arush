# Keys on names (label-free, identical definitions on train/test):
#  B0  empty-address vendor, name_core == name_core of exactly one S1 of the country (= R4)
#  BL  empty-address vendor, name_core shared by 2..5 S1, exactly one of them has the vendor's legal form (name_legal, non-empty)
#  C   domain-form vendor, spaceless name minus www./TLD == name_spaceless of exactly one S1 (also tried: == spaceless core)
#  D   vendor WITH address, name_core == name_core of exactly one S1 of the country, same city
import sys, time, polars as pl
from base import *
t0 = time.time()
split = sys.argv[1]
s1, V = tables(split)
s1 = s1.select("s1", "country", "core", "sp", "city", "key")
V = V.select("v", "country", "core", "sp", "dom", "indic", "aempty", "city", "key", "ntok_" if False else pl.col("ct").list.len().alias("vntok"))
a, b, c = ("s1", "s2", "s3") if split == "train" else ("t1", "t2", "t3")
leg1 = pl.scan_parquet(f"{W}/f2/norm_v2/{a}.parquet").select(s1=s1i(), leg=pl.col("name_legal").fill_null("")).collect()
legv = pl.concat([pl.scan_parquet(f"{W}/f2/norm_v2/{x}.parquet").select(v=vi(), leg=pl.col("name_legal").fill_null("")).collect() for x in (b, c)])
s1 = s1.join(leg1, on="s1"); V = V.join(legv, on="v")
out = []
nc = s1.filter(pl.col("core") != "").group_by("country", "core").agg(nc=pl.len())
E = V.filter(pl.col("aempty") & (pl.col("core") != ""))
x = E.join(nc.filter(pl.col("nc") == 1), on=["country", "core"]).join(s1.select("s1", "country", "core"), on=["country", "core"])
out.append(x.select("s1", "v", "country", key=pl.lit("B0")))
y = E.filter(pl.col("leg") != "").join(nc.filter(pl.col("nc").is_between(2, 5)), on=["country", "core"]).join(s1.select("s1", "country", "core", leg1="leg"), on=["country", "core"])
y = y.filter(pl.col("leg") == pl.col("leg1")).with_columns(nm=pl.len().over("v")).filter(pl.col("nm") == 1)
out.append(y.select("s1", "v", "country", key=pl.lit("BL")))
dsp = pl.col("sp").str.replace(r"^(https?://)?(www\.?)", "").str.replace(r"\.(com|in|co|net|org|fr|io|biz|info)(\.[a-z]{2})?$", "")
Dv = V.filter(pl.col("dom")).with_columns(sp=dsp)
ns = s1.group_by("country", "sp").agg(ns=pl.len())
d = Dv.join(ns.filter(pl.col("ns") == 1), on=["country", "sp"]).join(s1.select("s1", "country", "sp"), on=["country", "sp"])
out.append(d.select("s1", "v", "country", key=pl.lit("C")))
s1c = s1.with_columns(spc=pl.col("core").str.replace_all(" ", ""))
nsc = s1c.group_by("country", "spc").agg(nsc=pl.len())
d2 = Dv.join(nsc.filter(pl.col("nsc") == 1), left_on=["country", "sp"], right_on=["country", "spc"]).join(s1c.select("s1", "country", "spc"), left_on=["country", "sp"], right_on=["country", "spc"])
out.append(d2.select("s1", "v", "country", key=pl.lit("C2")))
A = V.filter(~pl.col("aempty") & (pl.col("core") != "") & (pl.col("city") != ""))
z = A.join(nc.filter(pl.col("nc") == 1), on=["country", "core"]).join(s1.select("s1", "country", "core", city1="city", key1="key"), on=["country", "core"])
z = z.filter(pl.col("city") == pl.col("city1")).with_columns(samekey=(pl.col("key") == pl.col("key1")).fill_null(False))
out.append(z.select("s1", "v", "country", key=pl.when(pl.col("samekey")).then(pl.lit("D_samekey")).otherwise(pl.lit("D_othkey"))))
X = pl.concat(out)
C = cands(split).with_columns(inw=pl.lit(True)).collect()
X = X.join(C, on=["s1", "v"], how="left").with_columns(pl.col("inw").fill_null(False))
aggs = [pl.len().alias("n"), (~pl.col("inw")).sum().alias("n_out")]
if split == "train":
    X = X.join(gt().with_columns(lab=pl.lit(1)), on=["s1", "v"], how="left").with_columns(pl.col("lab").fill_null(0))
    aggs += [pl.col("lab").filter(pl.col("inw")).mean().alias("P_in"), pl.col("lab").filter(~pl.col("inw")).mean().alias("P_out"), pl.col("lab").filter(~pl.col("inw")).sum().alias("tp_out")]
X.write_parquet(f"{R}/work/keyBCD_{split}.parquet")
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(80)
print(split); print(X.group_by("key", "country").agg(aggs).sort("key", "country"))
print(round(time.time() - t0, 1), "s")
