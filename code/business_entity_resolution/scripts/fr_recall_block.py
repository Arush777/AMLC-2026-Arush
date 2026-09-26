"""fr_recall step 2+3: address-key block for train (all S1) and test (all countries), recall table on
train true pairs vs dense_ft / dense_w50 / stock dense, candidates added per S1, noise types of the
block-only true pairs; France test additions and recovery of Anupam's France pairs outside all our
candidate sets. Needs keys_{train,test}.parquet from fr_recall_keystats.py."""
import os
import sys
import time

import numpy as np
import polars as pl

sys.path.insert(0, "/data/amlc/code")
from src.addr_block import KEY_TYPES, block  # noqa: E402

A = "/data/amlc"; OUT = "/data/amlc/exp26/fr_recall"
CAP = int(os.environ.get("CAP", "20")); MAXG = int(os.environ.get("MAXG", "400"))
KEYS = os.environ.get("KEYS", ",".join(KEY_TYPES)).split(",")
TAG = os.environ.get("TAG", "")
pl.Config.set_tbl_width_chars(230); pl.Config.set_tbl_rows(60); pl.Config.set_tbl_cols(30)
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)


def blk(split):
    f = f"{OUT}/block_{split}{TAG}.parquet"
    if not os.path.exists(f):
        k = pl.read_parquet(f"{OUT}/keys_{split}.parquet")
        log(f"blocking {split}: keys {KEYS}, cap {CAP}, max-group {MAXG}")
        b = block(k.filter(pl.col("src") == "S1"), k.filter(pl.col("src") != "S1"), KEYS, CAP, MAXG, workers=3)
        b.write_parquet(f)
        del k
    return pl.read_parquet(f)


# ============================== TRAIN ==============================
bt = blk("train")
s1c = pl.read_parquet(f"{OUT}/keys_train.parquet", columns=["entity_id", "ck", "src"]).filter(pl.col("src") == "S1") \
        .select(pl.col("entity_id").alias("s1_id"), "ck")
n_s1 = dict(s1c.group_by("ck").len().iter_rows())
log(f"train block: {bt.height:,} pairs; per S1 {bt.height / s1c.height:.2f}; by key: exact {bt['k_exact'].sum():,} "
    f"fuzzy {bt['k_fuzzy'].sum():,} coarse {bt['k_coarse'].sum():,}")
pairs = pl.read_parquet(f"{A}/parquet/pairs.parquet")
pairs = pairs.rename({pairs.columns[0]: "s1_id", pairs.columns[1]: "cand_id"}).unique().join(s1c, on="s1_id")
CANDS = {"ft": f"{A}/dense_ft/train_cands_scored.parquet", "w50": f"{A}/dense_w50/train_cands_scored.parquet",
         "stock": f"{A}/dense/train_cands_scored.parquet"}
hit = pairs
for n, f in CANDS.items():
    h = pl.scan_parquet(f).select("s1_id", "cand_id").join(pairs.lazy().select("s1_id", "cand_id"),
                                                           on=["s1_id", "cand_id"], how="inner").collect()
    hit = hit.join(h.with_columns(pl.lit(True).alias(n)), on=["s1_id", "cand_id"], how="left")
    log(f"true pairs in {n}: {h.height:,}")
hit = hit.join(bt.select("s1_id", "cand_id", pl.lit(True).alias("blk"), "k_exact", "k_fuzzy", "k_coarse"),
               on=["s1_id", "cand_id"], how="left")
hit = hit.with_columns(pl.col("ft", "w50", "stock", "blk", "k_exact", "k_fuzzy", "k_coarse").fill_null(False))
hit = hit.with_columns((pl.col("ft") | pl.col("w50") | pl.col("stock")).alias("any_dense"))
rows = []
for c in ["us", "india", "ALL"]:
    h = hit if c == "ALL" else hit.filter(pl.col("ck") == c)
    r = {"country": c, "true_pairs": h.height}
    for n in ["ft", "w50", "stock", "any_dense"]:
        r[n] = h[n].mean()
        r[n + "+blk"] = (h[n] | h["blk"]).mean()
        r[n + "+exact"] = (h[n] | h["k_exact"]).mean()
    r["blk_alone"] = h["blk"].mean()
    r["exact_alone"] = h["k_exact"].mean()
    rows.append(r)
rec = pl.DataFrame(rows)
print("\nRECALL of true train pairs (all 2.2M S1): dense sets alone, U block (all key types), U exact key only")
print(rec.select("country", "true_pairs", "ft", "ft+blk", "ft+exact", "w50", "w50+blk", "w50+exact", "stock",
                 "stock+blk", "stock+exact", "any_dense", "any_dense+blk", "blk_alone", "exact_alone")
      .with_columns(pl.col(pl.Float64).round(5)))
for n in ["ft", "w50", "stock", "any_dense"]:
    o = hit.filter(pl.col("blk") & ~pl.col(n))
    print(f"true pairs found ONLY by the block (not in {n}): {o.height:,} = {o.height / hit.height:.5f} of all true pairs; "
          f"by country {dict(o.group_by('ck').len().iter_rows())}; by key exact {o['k_exact'].sum():,} "
          f"fuzzy-only {(o['k_fuzzy'] & ~o['k_exact']).sum():,} coarse-only {(o['k_coarse'] & ~o['k_exact'] & ~o['k_fuzzy']).sum():,}")

# candidates added per S1 beyond each dense set
print("\nblock candidates per S1 and ADDED candidates per S1 (block pairs not already in the dense set)")
bs = bt.select("s1_id", "cand_id", "k_exact").join(s1c, on="s1_id")
add_rows = []
for n, f in CANDS.items():
    new = bs.lazy().join(pl.scan_parquet(f).select("s1_id", "cand_id"), on=["s1_id", "cand_id"], how="anti").collect()
    for c in ["us", "india"]:
        x = new.filter(pl.col("ck") == c)
        add_rows.append({"dense": n, "country": c, "added_pairs": x.height, "added_per_S1": x.height / n_s1[c],
                         "added_exact_per_S1": x["k_exact"].sum() / n_s1[c],
                         "S1_with_added": x["s1_id"].n_unique() / n_s1[c]})
    if n == "w50":
        new.write_parquet(f"{OUT}/block_train_notin_w50{TAG}.parquet")
    if n == "stock":
        new.write_parquet(f"{OUT}/block_train_notin_stock{TAG}.parquet")
print(pl.DataFrame(add_rows).with_columns(pl.col(pl.Float64).round(4)))
print("block per S1:", {c: round(bs.filter(pl.col("ck") == c).height / n_s1[c], 3) for c in n_s1})

# noise types of the true pairs found ONLY by the block (vs w50)
o = hit.filter(pl.col("blk") & ~pl.col("w50")).select("s1_id", "cand_id", "ck", "k_exact", "stock", "ft")
nm = ["entity_id", "raw_name", "raw_address", "name_core", "name_tokens", "name_spaceless", "name_is_domain_form",
      "name_has_indic_script"]
r1 = pl.read_parquet(f"{A}/norm_v2/s1.parquet", columns=nm).join(o.select(pl.col("s1_id").alias("entity_id")).unique(), on="entity_id")
r2 = pl.concat([pl.read_parquet(f"{A}/norm_v2/{t}.parquet", columns=nm).join(o.select(pl.col("cand_id").alias("entity_id")).unique(), on="entity_id")
                for t in ("s2", "s3")])
o = o.join(r1.rename({c: c + "_1" for c in nm if c != "entity_id"}).rename({"entity_id": "s1_id"}), on="s1_id") \
     .join(r2.rename({c: c + "_2" for c in nm if c != "entity_id"}).rename({"entity_id": "cand_id"}), on="cand_id")


def cat(r):
    t1 = set(r["name_tokens_1"] or []); t2 = set(r["name_tokens_2"] or [])
    v = (r["name_spaceless_2"] or "")
    if r["name_is_domain_form_2"]:
        return "domain"
    if r["name_has_indic_script_2"]:
        return "indic_script"
    if not v:
        return "vendor_name_empty"
    toks1 = r["name_tokens_1"] or []
    init = "".join(w[0] for w in toks1 if w)
    if 1 < len(v) <= 6 and v.isalpha() and len(t2) <= 2 and (v in init or all(ch in init for ch in v)):
        return "acronym"
    if not (t1 & t2):
        return "rename_no_shared_token"
    return "shares_token"


o = o.with_columns(pl.Series("noise", [cat(r) for r in o.iter_rows(named=True)]))
print("\nnoise type of true pairs found ONLY by the block (not in w50):")
print(o.group_by("ck", "noise").len().sort("ck", "len", descending=[False, True]))
print("\n12 examples (block-only true pairs, train):")
for r in o.sample(min(12, o.height), seed=5).iter_rows(named=True):
    print(f"  [{r['ck']}/{r['noise']}] {r['raw_name_1']} | {r['raw_address_1']}\n        -> {r['raw_name_2']} | {r['raw_address_2']}")
o.select("s1_id", "cand_id", "ck", "noise", "k_exact").write_parquet(f"{OUT}/train_blockonly_truepairs{TAG}.parquet")
del hit, pairs

# ============================== TEST ==============================
bte = blk("test")
t1c = pl.read_parquet(f"{OUT}/keys_test.parquet", columns=["entity_id", "ck", "src"]).filter(pl.col("src") == "S1") \
        .select(pl.col("entity_id").alias("s1_id"), "ck")
n_t1 = dict(t1c.group_by("ck").len().iter_rows())
bte = bte.join(t1c, on="s1_id")
print("\nTEST block per S1:", {c: round(bte.filter(pl.col("ck") == c).height / n_t1[c], 3) for c in n_t1})
TC = {"w50": f"{A}/dense_w50/test_cands_scored.parquet", "stock": f"{A}/dense/test_cands_scored.parquet",
      "ft": f"{A}/dense_ft/test_cands_scored.parquet", "ftce": f"{A}/dense_ft_ce/test_cands_scored.parquet"}
fr = bte.filter(pl.col("ck") == "france")
fr_ids = t1c.filter(pl.col("ck") == "france").select("s1_id")
anyc = None
for n, f in TC.items():
    c = pl.scan_parquet(f).select("s1_id", "cand_id").join(fr_ids.lazy(), on="s1_id", how="semi").collect()
    new = fr.join(c, on=["s1_id", "cand_id"], how="anti")
    print(f"TEST France: {n} cands {c.height:,} ({c.height / n_t1['france']:.2f}/S1); block pairs NOT in {n}: {new.height:,} "
          f"= {new.height / n_t1['france']:.3f} per S1 (exact-key {new['k_exact'].sum():,}); S1 with additions "
          f"{new['s1_id'].n_unique():,}")
    if n == "w50":
        new.write_parquet(f"{OUT}/block_testFR_notin_w50{TAG}.parquet")
    anyc = c if anyc is None else pl.concat([anyc, c]).unique()
for c in ("us", "india"):
    x = bte.filter(pl.col("ck") == c).join(pl.scan_parquet(TC["w50"]).select("s1_id", "cand_id")
                                            .join(t1c.filter(pl.col("ck") == c).lazy().select("s1_id"), on="s1_id", how="semi").collect(),
                                            on=["s1_id", "cand_id"], how="anti")
    print(f"TEST {c}: block pairs NOT in w50: {x.height:,} = {x.height / n_t1[c]:.3f} per S1")
newany = fr.join(anyc, on=["s1_id", "cand_id"], how="anti")
print(f"TEST France: block pairs outside ALL our candidate sets (w50|stock|ft|ftce): {newany.height:,} "
      f"({newany.height / n_t1['france']:.3f}/S1)")
# Anupam's France pairs
an = pl.read_csv(f"{A}/cmp/anupam_0982.tsv", separator="\t", quote_char=None,
                 schema={"source1_entity_id": pl.String, "matched_entity_ids": pl.String})
an = (an.filter(pl.col("matched_entity_ids").is_not_null() & (pl.col("matched_entity_ids") != ""))
        .with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
        .select(pl.col("source1_entity_id").alias("s1_id"), pl.col("matched_entity_ids").alias("cand_id"))
        .filter(pl.col("cand_id") != "").unique().join(fr_ids, on="s1_id", how="semi"))
ours = pl.read_csv(f"{A}/cmp/pf/matching_results_ce_USIN_refFR.tsv", separator="\t", quote_char=None,
                   schema={"source1_entity_id": pl.String, "matched_entity_ids": pl.String})
ours = (ours.filter(pl.col("matched_entity_ids").is_not_null() & (pl.col("matched_entity_ids") != ""))
          .with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids")
          .select(pl.col("source1_entity_id").alias("s1_id"), pl.col("matched_entity_ids").alias("cand_id"))
          .filter(pl.col("cand_id") != "").unique().join(fr_ids, on="s1_id", how="semi"))
out = an.join(anyc, on=["s1_id", "cand_id"], how="anti")
rec_ = out.join(fr, on=["s1_id", "cand_id"], how="inner")
print(f"\nAnupam France pairs: {an.height:,}; in block {an.join(fr, on=['s1_id', 'cand_id'], how='semi').height:,}; "
      f"outside ALL our France candidates: {out.height:,} (S1 {out['s1_id'].n_unique():,}); RECOVERED by the block: "
      f"{rec_.height:,} = {rec_.height / max(out.height, 1):.3f} (exact key {rec_['k_exact'].sum():,}, fuzzy-only "
      f"{(rec_['k_fuzzy'] & ~rec_['k_exact']).sum():,}, coarse-only {(rec_['k_coarse'] & ~rec_['k_exact'] & ~rec_['k_fuzzy']).sum():,})")
print(f"our 0.9812 France pairs: {ours.height:,}; in block {ours.join(fr, on=['s1_id', 'cand_id'], how='semi').height:,}")
# why are the rest not recovered?
kt = pl.read_parquet(f"{OUT}/keys_test.parquet", columns=["entity_id", "city", "num", "core", "k_exact"])
nr = out.join(fr, on=["s1_id", "cand_id"], how="anti").join(
    kt.rename({c: c + "_1" for c in ["city", "num", "core", "k_exact"]}).rename({"entity_id": "s1_id"}), on="s1_id").join(
    kt.rename({c: c + "_2" for c in ["city", "num", "core", "k_exact"]}).rename({"entity_id": "cand_id"}), on="cand_id")
nr = nr.with_columns(pl.when(pl.col("core_2") == "").then(pl.lit("vendor_no_street"))
                       .when(pl.col("k_exact_1") == pl.col("k_exact_2")).then(pl.lit("same_key_but_capped/crowded"))
                       .when(pl.col("num_1") != pl.col("num_2")).then(pl.lit("number_differs"))
                       .when(pl.col("city_1") != pl.col("city_2")).then(pl.lit("city_differs"))
                       .otherwise(pl.lit("street_differs")).alias("why"))
print("Anupam outside pairs NOT recovered, reason:", dict(nr.group_by("why").len().iter_rows()))
raw = pl.concat([pl.read_parquet(f"{A}/parquet/{t}.parquet", columns=["entity_id", "business_name", "business_address"])
                 for t in ("t1", "t2", "t3")])
ex = rec_.sample(min(20, rec_.height), seed=11).join(
    raw.rename({"entity_id": "s1_id", "business_name": "n1", "business_address": "a1"}), on="s1_id").join(
    raw.rename({"entity_id": "cand_id", "business_name": "n2", "business_address": "a2"}), on="cand_id")
print("\n20 raw examples of recovered pairs (Anupam France pairs outside all our candidates, found by the block):")
for r in ex.iter_rows(named=True):
    kt_ = "exact" if r["k_exact"] else ("fuzzy" if r["k_fuzzy"] else "coarse")
    print(f"  {r['s1_id']} | {r['n1']} | {r['a1']}\n     -> {r['cand_id']} | {r['n2']} | {r['a2']}   [{kt_}, name_sim {r['blk_name_sim']:.0f}, rank {r['blk_rank']}]")
rec_.write_parquet(f"{OUT}/anupam_fr_recovered{TAG}.parquet")
log("done")
