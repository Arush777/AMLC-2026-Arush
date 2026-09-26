"""Label-free generator-operation ("mechanism") pair features mx_* for a candidate table.

    python scripts/mech_features.py --cands IN.parquet --out OUT.parquet --norm-dir DIR \
        [--s1-table s1 --pool-tables s2,s3] --split train|test \
        (--universe OOF_OR_IDS.parquet | --countries france) [--only-universe-rows] [--workers 6]

For every candidate row whose S1 id is in the universe (S1 ids of --universe, or S1 records of
--countries), the pair is described with the forensic categoriser (exp26/forensics/fx.py: prep,
join_pairs, categorize) and these columns are derived, identically for every country and without
labels:

  mx_arel, mx_nrel        ordinal code of the address relation A0..A6 / name relation N0..N7 (fx.CAT_A/CAT_N)
  mx_n_add, mx_n_drop     vendor-only / S1-only name tokens left after typo-tolerant alignment (fx tt_n2 / tt_n1)
  mx_n_common             exactly shared name tokens (fx ncommon)
  mx_rep_sim              fuzz ratio of the replaced/replacing token when exactly one token is replaced (else NaN)
  mx_add_ratio            ratio_v_over_s1 (token_ratio.parquet, record country, SAME split as the table) of the
                          added/replacing token: the unaligned vendor-only token with the highest ratio
  mx_drop_ratio           same for the dropped/replaced token: the unaligned S1-only token with the lowest ratio
  mx_add_per_s1,          log(1 + per-million S1-name frequency) of those two tokens
  mx_drop_per_s1
  mx_cat_swap             exactly one token replaced (fx n1 = n2 = 1), rep_sim < 80 (0-100 scale), both tokens among
                          the country's top-300 S1-name tokens by per_s1 and both with ratio <= 1.3
  mx_num_shift_abs        |vendor house number - S1 house number| (numeric part of the street number; NaN if either missing)
  mx_num_shift_sig        |shift| in {3,4,5,7,9,11,13,15,17,19,21} (decoy signature)
  mx_num_shift_small      |shift| in {1,2} (typo noise)
  mx_legal                legal form 0 same / 1 added / 2 dropped / 3 swapped
  mx_street_sim,          fuzz ratio of street / city (fx street_sim / city_sim), -1 when either side is empty
  mx_city_sim

Rows outside the universe get nulls (src.features turns them into NaN; with --keep_s1 in
train_matcher they are only used for the competition context and never featurised). The output is a
copy of the input table (row order and columns unchanged) plus the mx_* columns; with
--only-universe-rows only the universe rows are written.

Work is split by S1 into chunks; the parent writes each joined chunk to a temp parquet and a
spawn pool of --workers processes categorises them (no forking of a polars-threaded parent).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import shutil
import sys
import time

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

FX_DIR = "/data/amlc/exp26/forensics"
TOKEN_RATIO = "/data/amlc/exp26/anatomy/token_ratio.parquet"
SIG = [3, 4, 5, 7, 9, 11, 13, 15, 17, 19, 21]
MX_FLOAT = ["mx_rep_sim", "mx_add_ratio", "mx_drop_ratio", "mx_add_per_s1", "mx_drop_per_s1", "mx_num_shift_abs",
            "mx_street_sim", "mx_city_sim"]
MX_INT = ["mx_arel", "mx_nrel", "mx_n_add", "mx_n_drop", "mx_n_common", "mx_cat_swap", "mx_num_shift_sig",
          "mx_num_shift_small", "mx_legal"]
MX_COLS = ["mx_arel", "mx_nrel", "mx_n_add", "mx_n_drop", "mx_n_common", "mx_rep_sim", "mx_add_ratio", "mx_drop_ratio",
           "mx_add_per_s1", "mx_drop_per_s1", "mx_cat_swap", "mx_num_shift_abs", "mx_num_shift_sig", "mx_num_shift_small",
           "mx_legal", "mx_street_sim", "mx_city_sim"]
_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)


def token_stats(split: str, topn: int = 300) -> pl.DataFrame:
    """country, t, ratio, lper (log1p per-million S1 frequency), top (in the country's top-``topn`` by per_s1)."""
    t = pl.read_parquet(TOKEN_RATIO, columns=["country", "t", "per_s1", "ratio_v_over_s1", "split"]).filter(pl.col("split") == split)
    t = t.with_columns(pl.col("per_s1").rank("ordinal", descending=True).over("country").alias("_rk"))
    return t.select("country", "t", pl.col("ratio_v_over_s1").cast(pl.Float32).alias("ratio"),
                    (pl.col("per_s1") * 1e6).log1p().cast(pl.Float32).alias("lper"), (pl.col("_rk") <= topn).alias("top"))


def mech_columns(P: pl.DataFrame, stats: pl.DataFrame) -> pl.DataFrame:
    """fx.categorize output (+ _r) -> _r + MX_COLS."""
    sys.path.insert(0, FX_DIR)
    from fx import CAT_A, CAT_N, _tt

    n = P.height
    # unaligned token lists after typo-tolerant alignment (same rule and size cap as fx.categorize)
    o1l, o2l = P["only1"].to_list(), P["only2"].to_list()
    n1, n2 = P["n1"].to_numpy(), P["n2"].to_numpy()
    u1, u2 = list(o1l), list(o2l)
    for i in np.flatnonzero((n1 >= 1) & (n2 >= 1)):
        a, b = o1l[i], o2l[i]
        if len(a) * len(b) > 64:
            continue
        x, y, _ = _tt(a, b)
        u1[i], u2[i] = x, y
    del o1l, o2l
    ck = P["country_1"].fill_null("").str.to_lowercase()
    T = pl.DataFrame({"_i": np.arange(n, dtype=np.int64), "country": ck,
                      "u1": pl.Series(u1, dtype=pl.List(pl.Utf8)), "u2": pl.Series(u2, dtype=pl.List(pl.Utf8))})
    del u1, u2

    def pick(col: str, best_max: bool, pre: str) -> pl.DataFrame:
        e = (T.select("_i", "country", col).explode(col).rename({col: "t"}).filter(pl.col("t").is_not_null())
             .join(stats.select("country", "t", "ratio", "lper"), on=["country", "t"], how="left")
             .filter(pl.col("ratio").is_not_null()))
        e = e.sort(["_i", "ratio"], descending=[False, best_max]).group_by("_i", maintain_order=True).first()
        return e.select("_i", pl.col("ratio").alias(f"mx_{pre}_ratio"), pl.col("lper").alias(f"mx_{pre}_per_s1"))

    add = pick("u2", True, "add")
    drop = pick("u1", False, "drop")
    # category swap: exactly one token replaced (not a typo), both frequent category/template words
    st = stats.select("country", "t", "ratio", "top")
    cs = (P.select(pl.int_range(n, dtype=pl.Int64).alias("_i"), ck.alias("country"), "n1", "n2", "rep_sim", "w_add", "w_drop")
          .join(st.rename({"t": "w_add", "ratio": "ra", "top": "ta"}), on=["country", "w_add"], how="left")
          .join(st.rename({"t": "w_drop", "ratio": "rd", "top": "td"}), on=["country", "w_drop"], how="left")
          .sort("_i")
          .select("_i", ((pl.col("n1") == 1) & (pl.col("n2") == 1) & (pl.col("rep_sim") < 80)
                         & pl.col("ta").fill_null(False) & pl.col("td").fill_null(False)
                         & (pl.col("ra") <= 1.3).fill_null(False) & (pl.col("rd") <= 1.3).fill_null(False))
                  .cast(pl.Int8).alias("mx_cat_swap")))
    arel_code = pl.col("arel").replace_strict({c: i for i, c in enumerate(CAT_A)}, return_dtype=pl.Int8)
    nrel_code = pl.col("nrel").replace_strict({c: i for i, c in enumerate(CAT_N)}, return_dtype=pl.Int8)
    sh = pl.col("num_shift").abs()
    legal = (pl.when(pl.col("legal_1").fill_null("") == pl.col("legal_2").fill_null("")).then(0)
             .when(pl.col("legal_1").fill_null("") == "").then(1)
             .when(pl.col("legal_2").fill_null("") == "").then(2).otherwise(3)).cast(pl.Int8)
    out = P.select(
        "_r", arel_code.alias("mx_arel"), nrel_code.alias("mx_nrel"),
        pl.col("tt_n2").cast(pl.Int8).alias("mx_n_add"), pl.col("tt_n1").cast(pl.Int8).alias("mx_n_drop"),
        pl.col("ncommon").clip(upper_bound=127).cast(pl.Int8).alias("mx_n_common"),
        pl.col("rep_sim").cast(pl.Float32).alias("mx_rep_sim"),
        sh.cast(pl.Float32).alias("mx_num_shift_abs"),
        pl.when(sh.is_null()).then(None).otherwise(sh.is_in(SIG)).cast(pl.Int8).alias("mx_num_shift_sig"),
        pl.when(sh.is_null()).then(None).otherwise((sh >= 1) & (sh <= 2)).cast(pl.Int8).alias("mx_num_shift_small"),
        legal.alias("mx_legal"),
        pl.when((pl.col("street_1") == "") | (pl.col("street_2") == "")).then(-1.0).otherwise(pl.col("street_sim"))
        .cast(pl.Float32).alias("mx_street_sim"),
        pl.when((pl.col("city_1") == "") | (pl.col("city_2") == "")).then(-1.0).otherwise(pl.col("city_sim"))
        .cast(pl.Float32).alias("mx_city_sim"),
    ).with_row_index("_i").with_columns(pl.col("_i").cast(pl.Int64))
    out = (out.join(add, on="_i", how="left").join(drop, on="_i", how="left").join(cs, on="_i", how="left")
           .sort("_i").select(["_r"] + MX_COLS))
    return out


def _work(args):
    """spawned worker: joined chunk parquet -> fx.categorize -> mx columns parquet."""
    inp, outp, split = args
    os.environ.setdefault("POLARS_MAX_THREADS", "1")
    sys.path.insert(0, FX_DIR)
    from fx import categorize

    t = time.time()
    J = pl.read_parquet(inp)
    r = J["_r"]
    P = categorize(J.drop("_r"), workers=1).with_columns(r)
    del J
    out = mech_columns(P, token_stats(split))
    assert out.height == P.height
    out.write_parquet(outp)
    os.remove(inp)
    return outp, out.height, time.time() - t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--norm-dir", required=True)
    ap.add_argument("--s1-table", default="s1")
    ap.add_argument("--pool-tables", default="s2,s3")
    ap.add_argument("--split", required=True, choices=["train", "test"], help="token_ratio split (= the table's split)")
    ap.add_argument("--universe", default=None, help="parquet with an s1_id column (e.g. a train_matcher oof.parquet)")
    ap.add_argument("--countries", default=None, help="comma list: universe = S1 records of these countries")
    ap.add_argument("--only-universe-rows", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk-rows", type=int, default=400_000)
    ap.add_argument("--tmp-dir", default=None)
    a = ap.parse_args()
    sys.path.insert(0, FX_DIR)
    from fx import join_pairs, prep

    tmp = a.tmp_dir or (a.out + ".tmp")
    os.makedirs(tmp, exist_ok=True)
    # ---- universe rows (global row index _r in file order)
    keys = pl.read_parquet(a.cands, columns=["s1_id", "cand_id"]).with_row_index("_r").with_columns(pl.col("_r").cast(pl.Int64))
    N = keys.height
    s1meta = pl.read_parquet(os.path.join(a.norm_dir, f"{a.s1_table}.parquet"), columns=["entity_id", "country"])
    if a.universe:
        U = pl.read_parquet(a.universe, columns=["s1_id"]).unique()
    else:
        cs = [c.strip().lower() for c in a.countries.split(",")]
        U = s1meta.filter(pl.col("country").str.to_lowercase().is_in(cs)).select(pl.col("entity_id").alias("s1_id")).unique()
    rows = keys.join(U, on="s1_id", how="semi")
    del keys
    log(f"{a.cands}: {N:,} rows; universe {U.height:,} S1 -> {rows.height:,} rows ({rows['s1_id'].n_unique():,} S1 with rows)")
    # ---- prep tables (only the ids needed)
    L = prep(pl.scan_parquet(os.path.join(a.norm_dir, f"{a.s1_table}.parquet"))).join(
        rows.select(pl.col("s1_id").alias("entity_id")).unique().lazy(), on="entity_id", how="semi").collect()
    V = prep(pl.concat([pl.scan_parquet(os.path.join(a.norm_dir, f"{t.strip()}.parquet")) for t in a.pool_tables.split(",")],
                       how="diagonal_relaxed")).join(
        rows.select(pl.col("cand_id").alias("entity_id")).unique().lazy(), on="entity_id", how="semi").collect()
    log(f"prep: S1 {L.height:,}, vendors {V.height:,}")
    # ---- chunks by S1
    ids = rows.select("s1_id").unique().sort("s1_id")
    nch = max(1, int(np.ceil(rows.height / a.chunk_rows)))
    ids = ids.with_columns((pl.int_range(pl.len()) % nch).alias("_c"))
    rows = rows.join(ids, on="s1_id")
    jobs = []
    for c in range(nch):
        p = rows.filter(pl.col("_c") == c).drop("_c")
        J = join_pairs(p, L, V)
        f = os.path.join(tmp, f"in_{c:04d}.parquet")
        J.write_parquet(f)
        jobs.append((f, os.path.join(tmp, f"mx_{c:04d}.parquet"), a.split))
    del rows, L, V, J
    log(f"wrote {nch} joined chunks to {tmp}; categorising with {a.workers} spawned workers")
    ctx = mp.get_context("spawn")
    os.environ["POLARS_MAX_THREADS"] = "1"
    done = 0
    with ctx.Pool(a.workers, maxtasksperchild=4) as pool:
        for outp, nr, secs in pool.imap_unordered(_work, jobs):
            done += nr
            log(f"   {os.path.basename(outp)}: {nr:,} rows in {secs:.0f}s ({done:,} done)")
    mx = pl.concat([pl.read_parquet(j[1]) for j in jobs]).sort("_r")
    assert mx["_r"].n_unique() == mx.height
    log(f"mx rows {mx.height:,}; null share: " + ", ".join(f"{c}={mx[c].null_count() / max(mx.height, 1):.3f}" for c in MX_COLS))
    # ---- write the copy: stream row groups, scatter mx by global row index
    pf = pq.ParquetFile(a.cands)
    r_all = mx["_r"].to_numpy()
    mx_np = {c: (mx[c].cast(pl.Float32).to_numpy(), mx[c].is_null().to_numpy()) for c in MX_COLS}
    types = {c: (pa.float32() if c in MX_FLOAT else pa.int8()) for c in MX_COLS}
    schema = pf.schema_arrow
    for c in MX_COLS:
        schema = schema.append(pa.field(c, types[c]))
    w = pq.ParquetWriter(a.out + ".part", schema, compression="zstd")
    lo = 0
    n_out = 0
    for rg in range(pf.num_row_groups):
        tb = pf.read_row_group(rg)
        hi = lo + tb.num_rows
        i0, i1 = np.searchsorted(r_all, lo), np.searchsorted(r_all, hi)
        pos = r_all[i0:i1] - lo
        if a.only_universe_rows:
            tb = tb.take(pa.array(pos))
            loc = np.arange(len(pos))
        else:
            loc = pos
        m = tb.num_rows
        for c in MX_COLS:
            v, isnull = mx_np[c]
            buf = np.zeros(m, dtype=np.float32)
            valid = np.zeros(m, dtype=bool)
            buf[loc] = v[i0:i1]
            valid[loc] = ~isnull[i0:i1]
            arr = pa.array(buf if c in MX_FLOAT else np.nan_to_num(buf, nan=0.0).astype(np.int8), mask=~valid, type=types[c])
            tb = tb.append_column(c, arr)
        w.write_table(tb)
        n_out += m
        lo = hi
    w.close()
    assert lo == N
    os.replace(a.out + ".part", a.out)
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"wrote {a.out}: {n_out:,} rows, {len(schema)} columns ({len(MX_COLS)} mx_), "
        f"{os.path.getsize(a.out) / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
