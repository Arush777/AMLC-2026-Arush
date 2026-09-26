"""fr_recall step 4: candidate files = dense candidates U address-key block, schema of dense_w50 plus the
boolean f_addr_key (pair produced by the address block). Block-only rows: from_reverse/f_e5_* False,
rank_e5_* -1 (not retrieved, as in the dense files), sim_bm25_* computed by src.add_pair_scores (same norm dir and settings as the dense
files), sim_e5_* NaN (w50 embeddings are not on the box; for the STOCK union EMB=1 computes them from the
stock e5 embeddings via mmap, which is slow on this disk, so the default leaves them NaN: that union is meant
for the encoder-free LOCO runs that drop sim_e5_*).

    python fr_recall_union.py stock_train | w50_train | w50_testFR
"""
import os
import subprocess
import sys
import time

import polars as pl

A = "/data/amlc"; OUT = "/data/amlc/exp26/fr_recall"; PY = "/data/venv/bin/python"
TAG = os.environ.get("TAG", "")
t0 = time.time()
SCHEMA = ["s1_id", "cand_id", "country", "src", "sim_e5_full", "sim_e5_name", "from_reverse", "f_e5_full", "f_e5_name",
          "rank_e5_full", "rank_e5_name", "sim_bm25_word", "sim_bm25_word_norm"]


def log(m):
    print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)


def score(inp, out, split, emb):
    cmd = [PY, "-m", "src.add_pair_scores", "--cands", inp, "--out", out, "--norm-dir", f"{A}/norm", "--split", split,
           "--bm25", "--workers", "3"]
    if emb:
        cmd += ["--emb-dir", f"{A}/hub/emb", "--no-in-memory"]
    log(" ".join(cmd))
    with open(out + ".log", "w") as f:
        subprocess.run(cmd, check=True, cwd=f"{A}/code", stdout=f, stderr=subprocess.STDOUT,
                       env={**os.environ, "POLARS_MAX_THREADS": "3", "OMP_NUM_THREADS": "3"})
    log(open(out + ".log").read().strip().splitlines()[-1])


def build(dense, blk, out, split, emb, s1_filter=None):
    b = pl.read_parquet(blk, columns=["s1_id", "cand_id", "country", "src"])
    if s1_filter is not None:
        b = b.join(s1_filter, on="s1_id", how="semi")
    lf = pl.scan_parquet(dense)
    if s1_filter is not None:
        lf = lf.join(s1_filter.lazy(), on="s1_id", how="semi")
    keys = lf.select("s1_id", "cand_id")
    only = b.lazy().join(keys, on=["s1_id", "cand_id"], how="anti").collect(engine="streaming")
    log(f"{out}: block {b.height:,} pairs, of which NOT in {os.path.basename(os.path.dirname(dense))}: {only.height:,}")
    tmp_in, tmp_sc = out + ".blockonly.parquet", out + ".blockonly_scored.parquet"
    only.write_parquet(tmp_in)
    score(tmp_in, tmp_sc, split, emb)
    bo = pl.read_parquet(tmp_sc)
    bo = bo.with_columns(pl.lit(False).alias("from_reverse"), pl.lit(False).alias("f_e5_full"),
                         pl.lit(False).alias("f_e5_name"), pl.lit(-1, pl.Int32).alias("rank_e5_full"),
                         pl.lit(-1, pl.Int32).alias("rank_e5_name"))
    for c in ("sim_e5_full", "sim_e5_name"):
        if c not in bo.columns:
            bo = bo.with_columns(pl.lit(float("nan"), pl.Float32).alias(c))
    bo = bo.select(SCHEMA).with_columns(pl.lit(True).alias("f_addr_key"))
    flag = b.select("s1_id", "cand_id", pl.lit(True).alias("f_addr_key"))
    main = (lf.select(SCHEMA).join(flag.lazy(), on=["s1_id", "cand_id"], how="left")
              .with_columns(pl.col("f_addr_key").fill_null(False)))
    sch = pl.scan_parquet(dense).collect_schema()
    bo = bo.with_columns(*[pl.col(c).cast(sch[c]) for c in SCHEMA])
    pl.concat([main, bo.lazy()], how="vertical").sink_parquet(out, compression="zstd")
    d = pl.scan_parquet(out).select(pl.len().alias("rows"), pl.col("s1_id").n_unique().alias("s1"),
                                    pl.col("f_addr_key").sum().alias("flag"),
                                    pl.col("sim_e5_full").is_nan().sum().alias("e5_nan"),
                                    pl.col("sim_bm25_word").is_nan().sum().alias("bm25_nan")).collect()
    log(f"wrote {out}: {d.row(0, named=True)}")
    os.remove(tmp_in)


what = sys.argv[1]
if what == "stock_train":
    build(f"{A}/dense/train_cands_scored.parquet", f"{OUT}/block_train{TAG}.parquet",
          f"{OUT}/train_cands_stock_addr{TAG}.parquet", "train", emb=os.environ.get("EMB", "0") == "1")
elif what == "w50_train":
    build(f"{A}/dense_w50/train_cands_scored.parquet", f"{OUT}/block_train{TAG}.parquet",
          f"{OUT}/train_cands_w50_addr{TAG}.parquet", "train", emb=False)
elif what == "w50_testFR":
    fr = (pl.read_parquet(f"{OUT}/keys_test.parquet", columns=["entity_id", "src", "ck"])
            .filter((pl.col("src") == "S1") & (pl.col("ck") == "france")).select(pl.col("entity_id").alias("s1_id")))
    build(f"{A}/dense_w50/test_cands_scored.parquet", f"{OUT}/block_test{TAG}.parquet",
          f"{OUT}/test_cands_w50_addr_FR{TAG}.parquet", "test", emb=False, s1_filter=fr)
else:
    raise SystemExit(what)
