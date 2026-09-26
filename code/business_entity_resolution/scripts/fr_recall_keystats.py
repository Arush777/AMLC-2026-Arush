"""fr_recall step 1: build address keys for train + test, measure key agreement on true train pairs,
key crowding, and France test vendor coverage. Writes keys_{train,test}.parquet to OUT."""
import os
import sys
import time

import polars as pl

sys.path.insert(0, "/data/amlc/code")
from src.addr_block import load_side, num_compatible  # noqa: E402

A = "/data/amlc"; OUT = "/data/amlc/exp26/fr_recall"; NORM = f"{A}/norm_v2"
pl.Config.set_tbl_width_chars(220); pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(30)
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)


for split, tabs in (("train", ("s1", "s2", "s3")), ("test", ("t1", "t2", "t3"))):
    f = f"{OUT}/keys_{split}.parquet"  # v2 keys (rebuilt)
    if not os.path.exists(f):
        d = load_side(NORM, tabs)
        d.write_parquet(f)
        log(f"keys {split}: {d.height:,}")
kt = pl.read_parquet(f"{OUT}/keys_train.parquet")
K = ["k_exact", "k_pre", "k_suf", "k_stn", "k_cst", "k_sn"]
log(f"train keys loaded {kt.height:,}")
# key coverage per source / country
print(kt.group_by("src", "ck").agg(pl.len(), *[pl.col(k).is_not_null().mean().alias(k) for k in K],
                                   (pl.col("num") != "").mean().alias("num"), (pl.col("city") != "").mean().alias("city"))
        .sort("src", "ck"))

# ---- agreement on true pairs
pairs = pl.read_parquet(f"{A}/parquet/pairs.parquet")
pairs = pairs.rename({pairs.columns[0]: "s1_id", pairs.columns[1]: "cand_id"}).unique()
a = kt.filter(pl.col("src") == "S1").select(pl.col("entity_id").alias("s1_id"), "ck", "city", "num", "core",
                                            *[pl.col(k).alias(k + "_1") for k in K])
b = kt.filter(pl.col("src") != "S1").select(pl.col("entity_id").alias("cand_id"), pl.col("city").alias("city_2"),
                                            pl.col("num").alias("num_2"), pl.col("core").alias("core_2"),
                                            *[pl.col(k).alias(k + "_2") for k in K])
tp = pairs.join(a, on="s1_id").join(b, on="cand_id")
eq = {k: (pl.col(k + "_1") == pl.col(k + "_2")).fill_null(False) for k in K}
tp = tp.with_columns(pl.Series("_ncomp", num_compatible(tp["num"], tp["num_2"])))
tp = tp.with_columns(
    eq["k_exact"].alias("e_exact"),
    (eq["k_pre"] | eq["k_suf"]).alias("e_fuzzy"),
    eq["k_stn"].alias("e_stn"),
    (eq["k_cst"] & pl.col("_ncomp")).alias("e_cst"),
    (eq["k_sn"] & ((pl.col("city") == "") | (pl.col("city_2") == ""))).alias("e_sn"),
    ((pl.col("city") != "") & (pl.col("city") == pl.col("city_2"))).alias("same_city"),
    ((pl.col("num") != "") & (pl.col("num") == pl.col("num_2"))).alias("same_num"),
    ((pl.col("core") != "") & (pl.col("core") == pl.col("core_2"))).alias("same_core"),
    ((pl.col("core_2") == "") & (pl.col("num_2") == "") & (pl.col("city_2") == "")).alias("v_noaddr"),
)
tp = tp.with_columns((pl.col("e_exact") | pl.col("e_fuzzy")).alias("e_ex_fz"),
                     (pl.col("e_exact") | pl.col("e_fuzzy") | pl.col("e_stn")).alias("e_ex_fz_stn"),
                     (pl.col("e_exact") | pl.col("e_fuzzy") | pl.col("e_stn") | pl.col("e_cst") | pl.col("e_sn")).alias("e_any"))
print("\nTRUE TRAIN PAIRS: share whose keys are equal (per country)")
print(tp.group_by("ck").agg(pl.len().alias("pairs"), *[pl.col(c).mean() for c in
                            ["e_exact", "e_fuzzy", "e_ex_fz", "e_stn", "e_ex_fz_stn", "e_cst", "e_sn", "e_any", "same_city", "same_num",
                             "same_core", "v_noaddr"]]).sort("ck"))
# why exact fails when the vendor has an address
miss = tp.filter(~pl.col("e_exact") & ~pl.col("v_noaddr"))
print("\nexact-key misses with a vendor address: breakdown (same_city, same_num, same_core)")
print(miss.group_by("ck", "same_city", "same_num", "same_core").len().sort("ck", "len", descending=[False, True]).head(24))
raw = pl.concat([pl.read_parquet(f"{A}/parquet/{t}.parquet", columns=["entity_id", "business_address"]) for t in ("s1", "s2", "s3")])
ex = miss.filter(pl.col("same_city") & pl.col("same_num") & ~pl.col("same_core")).sample(12, seed=1)
ex = ex.join(raw.rename({"entity_id": "s1_id", "business_address": "a1"}), on="s1_id").join(
    raw.rename({"entity_id": "cand_id", "business_address": "a2"}), on="cand_id")
print("\nexamples: same city+number, street core differs")
for r in ex.iter_rows(named=True):
    print(f"  [{r['ck']}] {r['a1']}  ||  {r['a2']}   core1={r['core']} core2={r['core_2']}")
tp.select("s1_id", "cand_id", "ck", "e_exact", "e_fuzzy", "e_stn", "e_cst", "e_sn", "e_any", "v_noaddr").write_parquet(
    f"{OUT}/truepairs_keyeq.parquet")

# ---- crowding: pool records per exact key, seen from each S1
pool = kt.filter(pl.col("src") != "S1")
for k in ["k_exact", "k_stn", "k_cst"]:
    g = pool.filter(pl.col(k).is_not_null()).group_by(k).len()
    s = a.select("s1_id", "ck", pl.col(k + "_1").alias(k)).join(g, on=k, how="left").with_columns(pl.col("len").fill_null(0))
    print(f"\ncrowding {k}: pool records sharing the S1's key")
    print(s.group_by("ck").agg(pl.col("len").mean().alias("mean"), pl.col("len").quantile(0.5).alias("p50"),
                               pl.col("len").quantile(0.9).alias("p90"), pl.col("len").quantile(0.99).alias("p99"),
                               pl.col("len").max().alias("max"), (pl.col("len") > 20).mean().alias(">20"),
                               (pl.col("len") > 400).mean().alias(">400"), pl.col("len").sum().alias("join_rows")).sort("ck"))

# ---- France test
te = pl.read_parquet(f"{OUT}/keys_test.parquet")
print(te.group_by("src", "ck").agg(pl.len(), *[pl.col(k).is_not_null().mean().alias(k) for k in K]).sort("src", "ck"))
for c in ("france", "us", "india"):
    s1k = te.filter((pl.col("src") == "S1") & (pl.col("ck") == c))
    v = te.filter((pl.col("src") != "S1") & (pl.col("ck") == c))
    res = {"vendors": v.height}
    for k in K:
        res[k] = round(v.join(s1k.select(k).unique().drop_nulls(), on=k, how="semi").height / v.height, 4)
    anyk = pl.lit(False)
    hit = v.select("entity_id")
    for k in ("k_exact", "k_pre", "k_suf", "k_stn"):
        hit = hit.join(v.join(s1k.select(k).unique().drop_nulls(), on=k, how="semi").select("entity_id").with_columns(pl.lit(True).alias(k)), on="entity_id", how="left")
    res["exact|pre|suf|stn"] = round(hit.select(pl.any_horizontal(pl.col("k_exact", "k_pre", "k_suf", "k_stn").fill_null(False))).to_series().mean(), 4)
    print(f"TEST {c}: share of vendors whose key equals some {c} S1 key: {res}")
    g = v.filter(pl.col("k_exact").is_not_null()).group_by("k_exact").len()
    s = s1k.join(g, on="k_exact", how="left").with_columns(pl.col("len").fill_null(0))
    print(f"   crowding k_exact test {c}: mean {s['len'].mean():.2f} p50 {s['len'].quantile(0.5)} p90 {s['len'].quantile(0.9)} "
          f"p99 {s['len'].quantile(0.99)} max {s['len'].max()} >20 {(s['len'] > 20).mean():.4f}")
log("done")
