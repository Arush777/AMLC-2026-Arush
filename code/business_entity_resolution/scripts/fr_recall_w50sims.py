"""fr_recall: fill the w50 e5 cosine (sim_e5_full, sim_e5_name) of the block-only rows of the w50 unions from the
w50 embeddings backed up to S3 (emb_hub/emb_w50, written by the backup lane), so the France scorer sees the same
features for address-block candidates as for dense ones. One npy at a time is downloaded to OUT/w50emb, the
needed rows are gathered, the file is deleted. A sample of existing dense_w50 rows is recomputed as a check.

    python fr_recall_w50sims.py test|train
Writes OUT/w50sims_<split>.parquet (s1_id, cand_id, sim_e5_full, sim_e5_name) and
OUT/{test_cands_w50_addr_FR,train_cands_w50_addr}_e5.parquet (the union with those sims filled in)."""
import os
import subprocess
import sys
import time

import numpy as np
import polars as pl

A = "/data/amlc"; OUT = "/data/amlc/exp26/fr_recall"; D = f"{OUT}/w50emb"; S3 = "s3://amlc-2026-478982785786/emb_hub/emb_w50"
split = sys.argv[1]
TABS = {"test": ("t1", ["t2", "t3"]), "train": ("s1", ["s2", "s3"])}[split]
UNION = {"test": f"{OUT}/test_cands_w50_addr_FR", "train": f"{OUT}/train_cands_w50_addr"}[split]
DENSE = {"test": f"{A}/dense_w50/test_cands_scored.parquet", "train": f"{A}/dense_w50/train_cands_scored.parquet"}[split]
os.makedirs(D, exist_ok=True)
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)


def fetch(variant, t):
    f = f"{D}/{variant}_{t}.npy"
    if not os.path.exists(f):
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", f"{S3}/e5_{variant}/{t}.npy", f], check=True)
    ids = f"{D}/{variant}_{t}_ids.parquet"
    if not os.path.exists(ids):
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", f"{S3}/e5_{variant}/{t}_ids.parquet", ids], check=True)
    return f, pl.read_parquet(ids).with_row_index("row").rename({"entity_id": "id"})


def gather(variant, tables, need_ids):
    """{id: float16 vector} as (ids DataFrame with position, matrix) for need_ids from the given tables."""
    parts, mats, off = [], [], 0
    for t in tables:
        f, ids = fetch(variant, t)
        m = ids.join(need_ids, on="id", how="inner").sort("row")
        E = np.load(f, mmap_mode="r")
        mats.append(np.asarray(E[m["row"].to_numpy()]))
        parts.append(m.select("id", pl.int_range(off, off + m.height, eager=False).alias("pos")))
        off += m.height
        del E
        os.remove(f)
        log(f"   {variant}/{t}: {m.height:,} rows gathered")
    return pl.concat(parts), np.concatenate(mats)


blockonly = pl.read_parquet(f"{UNION}.parquet.blockonly_scored.parquet", columns=["s1_id", "cand_id"])
check = (pl.scan_parquet(DENSE).select("s1_id", "cand_id", "sim_e5_full", "sim_e5_name")
         .join(blockonly.lazy().select("s1_id").unique(), on="s1_id", how="semi").head(20000).collect())
pairs = pl.concat([blockonly, check.select("s1_id", "cand_id")]).unique()
log(f"{split}: {blockonly.height:,} block-only pairs + {check.height:,} check pairs")
res = pairs
for variant in ("full", "name"):
    i1, E1 = gather(variant, [TABS[0]], pairs.select(pl.col("s1_id").alias("id")).unique())
    i2, E2 = gather(variant, TABS[1], pairs.select(pl.col("cand_id").alias("id")).unique())
    x = (pairs.with_row_index("_i").join(i1.rename({"id": "s1_id", "pos": "p1"}), on="s1_id", how="left")
         .join(i2.rename({"id": "cand_id", "pos": "p2"}), on="cand_id", how="left").sort("_i"))
    ok = x["p1"].is_not_null().to_numpy() & x["p2"].is_not_null().to_numpy()
    p1 = x["p1"].fill_null(0).to_numpy(); p2 = x["p2"].fill_null(0).to_numpy()
    sim = np.full(x.height, np.nan, dtype=np.float32)
    for lo in range(0, x.height, 500_000):
        hi = min(lo + 500_000, x.height)
        sim[lo:hi] = np.einsum("ij,ij->i", E1[p1[lo:hi]].astype(np.float32), E2[p2[lo:hi]].astype(np.float32))
    sim[~ok] = np.nan
    res = res.join(x.select("s1_id", "cand_id", pl.Series(f"sim_e5_{variant}", sim)), on=["s1_id", "cand_id"])
    log(f"{variant}: {ok.sum():,}/{x.height:,} pairs with both vectors")
    del E1, E2
c = check.join(res.rename({"sim_e5_full": "f2", "sim_e5_name": "n2"}), on=["s1_id", "cand_id"])
log(f"CHECK vs stored dense_w50 sims on {c.height:,} rows: max |diff| full "
    f"{(c['sim_e5_full'] - c['f2']).abs().max():.5f} name {(c['sim_e5_name'] - c['n2']).abs().max():.5f}; "
    f"mean |diff| full {(c['sim_e5_full'] - c['f2']).abs().mean():.6f}")
res = res.join(blockonly, on=["s1_id", "cand_id"], how="semi")
res.write_parquet(f"{OUT}/w50sims_{split}.parquet")
log(f"block-only sims: full mean {res['sim_e5_full'].mean():.4f} NaN {res['sim_e5_full'].is_nan().sum():,}; "
    f"name mean {res['sim_e5_name'].mean():.4f}")
u = (pl.scan_parquet(f"{UNION}.parquet")
     .join(res.lazy().rename({"sim_e5_full": "_f", "sim_e5_name": "_n"}), on=["s1_id", "cand_id"], how="left")
     .with_columns(pl.coalesce(pl.col("_f"), pl.col("sim_e5_full")).cast(pl.Float32).alias("sim_e5_full"),
                   pl.coalesce(pl.col("_n"), pl.col("sim_e5_name")).cast(pl.Float32).alias("sim_e5_name"))
     .drop("_f", "_n"))
u.sink_parquet(f"{UNION}_e5.parquet", compression="zstd")
d = pl.scan_parquet(f"{UNION}_e5.parquet").select(pl.len().alias("rows"), pl.col("f_addr_key").sum().alias("flag"),
                                                  pl.col("sim_e5_full").is_nan().sum().alias("e5_nan")).collect()
log(f"wrote {UNION}_e5.parquet: {d.row(0, named=True)}")
