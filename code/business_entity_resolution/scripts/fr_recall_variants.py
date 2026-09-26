"""fr_recall: key-type variants of the address block. All pairs of every key type are joined once (train: all
2.2M S1; test: France S1), then each variant = subset of key types + cap. Reports train recall (w50 U block,
stock U block) per country, added candidates per S1 beyond w50 (train US/India, France test), and how many of
Anupam's France pairs outside all our candidate sets each variant recovers. Also France number/city/street
agreement on Anupam's France pairs (proxy for the France address noise)."""
import os
import sys
import time

import polars as pl

sys.path.insert(0, "/data/amlc/code")
from src.addr_block import KEY_SPEC, key_pairs, name_sims, num_compatible, rank_cap  # noqa: E402

A = "/data/amlc"; OUT = "/data/amlc/exp26/fr_recall"
ALLK = ["exact", "pre", "suf", "stn", "cst", "cstx", "sn"]
VARIANTS = {"A_exact": ["exact"], "B_exact_typo": ["exact", "pre", "suf"], "C_B+state": ["exact", "pre", "suf", "stn"],
            "D_B+cstx": ["exact", "pre", "suf", "cstx"], "E_C+cstx": ["exact", "pre", "suf", "stn", "cstx"],
            "F_full": ["exact", "pre", "suf", "stn", "cst", "sn"]}
CAPS = [20, 10]
pl.Config.set_tbl_width_chars(230); pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(30)
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)


def all_pairs(split, countries=None):
    f = f"{OUT}/keypairs_{split}.parquet"
    if not os.path.exists(f):
        k = pl.read_parquet(f"{OUT}/keys_{split}.parquet")
        if countries:
            k = k.filter(pl.col("ck").is_in(countries))
        s1, pool = k.filter(pl.col("src") == "S1"), k.filter(pl.col("src") != "S1")
        name_sims(key_pairs(s1, pool, ALLK, 400, 3), s1, pool, 3).write_parquet(f)
        del k, s1, pool
    return pl.read_parquet(f)


# ---------------- train
ptr = all_pairs("train")
log(f"train key pairs (all key types, uncapped): {ptr.height:,}")
s1c = pl.read_parquet(f"{OUT}/keys_train.parquet", columns=["entity_id", "ck", "src"]).filter(pl.col("src") == "S1") \
        .select(pl.col("entity_id").alias("s1_id"), "ck")
n_s1 = dict(s1c.group_by("ck").len().iter_rows())
pairs = pl.read_parquet(f"{A}/parquet/pairs.parquet")
pairs = pairs.rename({pairs.columns[0]: "s1_id", pairs.columns[1]: "cand_id"}).unique().join(s1c, on="s1_id")
W50 = f"{A}/dense_w50/train_cands_scored.parquet"; STK = f"{A}/dense/train_cands_scored.parquet"
hit = pairs
for n, f in (("w50", W50), ("stock", STK)):
    h = pl.scan_parquet(f).select("s1_id", "cand_id").join(pairs.lazy().select("s1_id", "cand_id"), on=["s1_id", "cand_id"]).collect()
    hit = hit.join(h.with_columns(pl.lit(True).alias(n)), on=["s1_id", "cand_id"], how="left")
hit = hit.with_columns(pl.col("w50", "stock").fill_null(False))
w50keys = pl.scan_parquet(W50).select("s1_id", "cand_id").collect()
stkkeys = pl.scan_parquet(STK).select("s1_id", "cand_id").collect()
log("train dense keys loaded")
rows = []
for cap in CAPS:
    for v, ks in VARIANTS.items():
        b = rank_cap(ptr, ks, cap).select("s1_id", "cand_id", "k_exact").join(s1c, on="s1_id")
        h = hit.join(b.select("s1_id", "cand_id", pl.lit(True).alias("blk")), on=["s1_id", "cand_id"], how="left") \
               .with_columns(pl.col("blk").fill_null(False))
        new_w = b.join(w50keys, on=["s1_id", "cand_id"], how="anti")
        new_s = b.join(stkkeys, on=["s1_id", "cand_id"], how="anti")
        for c in ("us", "india"):
            x = h.filter(pl.col("ck") == c)
            rows.append({"variant": v, "cap": cap, "country": c, "blk_per_S1": b.filter(pl.col("ck") == c).height / n_s1[c],
                         "w50": x["w50"].mean(), "w50+blk": (x["w50"] | x["blk"]).mean(),
                         "stock": x["stock"].mean(), "stock+blk": (x["stock"] | x["blk"]).mean(),
                         "added_vs_w50_per_S1": new_w.filter(pl.col("ck") == c).height / n_s1[c],
                         "added_vs_stock_per_S1": new_s.filter(pl.col("ck") == c).height / n_s1[c],
                         "recovered_vs_w50": (x["blk"] & ~x["w50"]).sum(), "recovered_vs_stock": (x["blk"] & ~x["stock"]).sum()})
        log(f"train variant {v} cap {cap} done")
tr = pl.DataFrame(rows)
print("\nTRAIN (all 2.2M S1): recall of true pairs and added candidates per S1, per block variant")
print(tr.with_columns(pl.col(pl.Float64).round(5)))
tr.write_csv(f"{OUT}/variants_train.csv")
del ptr, hit, w50keys, stkkeys

# ---------------- France test
pte = all_pairs("testFR", ["france"]) if os.path.exists(f"{OUT}/keypairs_testFR.parquet") else None
if pte is None:
    k = pl.read_parquet(f"{OUT}/keys_test.parquet").filter(pl.col("ck") == "france")
    s1, pool = k.filter(pl.col("src") == "S1"), k.filter(pl.col("src") != "S1")
    name_sims(key_pairs(s1, pool, ALLK, 400, 3), s1, pool, 3).write_parquet(f"{OUT}/keypairs_testFR.parquet")
    pte = pl.read_parquet(f"{OUT}/keypairs_testFR.parquet")
kt = pl.read_parquet(f"{OUT}/keys_test.parquet", columns=["entity_id", "src", "ck", "city", "num", "core"])
fr_ids = kt.filter((pl.col("src") == "S1") & (pl.col("ck") == "france")).select(pl.col("entity_id").alias("s1_id"))
NFR = fr_ids.height
TC = {"w50": f"{A}/dense_w50/test_cands_scored.parquet", "stock": f"{A}/dense/test_cands_scored.parquet",
      "ft": f"{A}/dense_ft/test_cands_scored.parquet", "ftce": f"{A}/dense_ft_ce/test_cands_scored.parquet"}
cs = {n: pl.scan_parquet(f).select("s1_id", "cand_id").join(fr_ids.lazy(), on="s1_id", how="semi").collect() for n, f in TC.items()}
anyc = pl.concat(list(cs.values())).unique()
an = pl.read_csv(f"{A}/cmp/anupam_0982.tsv", separator="\t", quote_char=None,
                 schema={"source1_entity_id": pl.String, "matched_entity_ids": pl.String})
an = (an.filter(pl.col("matched_entity_ids").is_not_null() & (pl.col("matched_entity_ids") != ""))
        .with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
        .select(pl.col("source1_entity_id").alias("s1_id"), pl.col("matched_entity_ids").alias("cand_id"))
        .filter(pl.col("cand_id") != "").unique().join(fr_ids, on="s1_id", how="semi"))
out = an.join(anyc, on=["s1_id", "cand_id"], how="anti")
an_out_w50 = an.join(cs["w50"], on=["s1_id", "cand_id"], how="anti")
rows = []
for cap in CAPS:
    for v, ks in VARIANTS.items():
        b = rank_cap(pte, ks, cap)
        new_w = b.join(cs["w50"], on=["s1_id", "cand_id"], how="anti")
        new_s = b.join(cs["stock"], on=["s1_id", "cand_id"], how="anti")
        rows.append({"variant": v, "cap": cap, "blk_per_S1": b.height / NFR, "added_vs_w50_per_S1": new_w.height / NFR,
                     "added_vs_stock_per_S1": new_s.height / NFR,
                     "anupam_in_blk": an.join(b, on=["s1_id", "cand_id"], how="semi").height,
                     "anupam_outside_w50_recovered": an_out_w50.join(b, on=["s1_id", "cand_id"], how="semi").height,
                     "anupam_outside_ALL_recovered": out.join(b, on=["s1_id", "cand_id"], how="semi").height})
te = pl.DataFrame(rows)
print(f"\nFRANCE TEST ({NFR:,} S1): w50 {cs['w50'].height / NFR:.2f}/S1, stock {cs['stock'].height / NFR:.2f}/S1; Anupam France pairs "
      f"{an.height:,}, outside w50 {an_out_w50.height:,}, outside ALL our candidate sets {out.height:,}")
print(te.with_columns(pl.col(pl.Float64).round(3)))
te.write_csv(f"{OUT}/variants_testFR.csv")

# ---------------- France address noise proxy: Anupam's France pairs vs train true pairs
def agree(pr, keys):
    k1 = keys.select(pl.col("entity_id").alias("s1_id"), pl.col("city").alias("c1"), pl.col("num").alias("n1"), pl.col("core").alias("s1c"))
    k2 = keys.select(pl.col("entity_id").alias("cand_id"), pl.col("city").alias("c2"), pl.col("num").alias("n2"), pl.col("core").alias("s2c"))
    x = pr.join(k1, on="s1_id").join(k2, on="cand_id")
    x = x.with_columns(pl.Series("ncomp", num_compatible(x["n1"], x["n2"])), pl.Series("ncx", num_compatible(x["n1"], x["n2"], strict=True)))
    has = (pl.col("s2c") != "") | (pl.col("n2") != "")
    return x.select(pl.len().alias("pairs"), (~has).mean().alias("vendor_no_street_no_num"),
                    ((pl.col("c1") == pl.col("c2")) & has).mean().alias("same_city"),
                    ((pl.col("n1") == pl.col("n2")) & (pl.col("n1") != "")).mean().alias("same_num"),
                    ((pl.col("n2") == "") & has).mean().alias("vendor_num_missing"),
                    ((pl.col("n1") != pl.col("n2")) & (pl.col("n2") != "")).mean().alias("num_differs"),
                    ((pl.col("n1") != pl.col("n2")) & (pl.col("n2") != "") & pl.col("ncomp")).mean().alias("num_differs_compat"),
                    ((pl.col("n1") != pl.col("n2")) & (pl.col("n2") != "") & pl.col("ncx")).mean().alias("num_differs_strict"),
                    ((pl.col("s1c") == pl.col("s2c")) & (pl.col("s1c") != "")).mean().alias("same_core"))


print("\naddress agreement: Anupam France pairs (test) vs true train pairs (US)")
print(pl.concat([agree(an, kt).with_columns(pl.lit("anupam_FR").alias("set")),
                 agree(an_out_w50, kt).with_columns(pl.lit("anupam_FR_outside_w50").alias("set")),
                 agree(pairs.filter(pl.col("ck") == "us").select("s1_id", "cand_id"),
                       pl.read_parquet(f"{OUT}/keys_train.parquet", columns=["entity_id", "city", "num", "core"])).with_columns(pl.lit("train_US_true").alias("set"))])
      .with_columns(pl.col(pl.Float64).round(4)))
log("done")
