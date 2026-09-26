"""fr_features: label-free pair descriptors + side feature tables for the France route (round 2).

    python frfeat.py side  --cands CANDS.parquet --norm-dir DIR --s1-table s1 --pool-tables s2,s3 \
                           (--universe OOF.parquet | --all-rows) --roles-out ROLES.parquet --out SIDE.parquet
    python frfeat.py dash  --probs PAIR_PROBS.parquet --norm-dir DIR --s1-table t1 --pool-tables t2,t3 --out DASH.json

Side table = row index _r of the candidate table + the new mx_ features for the selected rows (universe S1 ids or all rows):

  mx_fs_dno         signed first-number shift  vendor street number - S1 street number (NaN if either is missing)
  mx_fs_first_pos   dno in +SET, SET = {1,2,3,4,5,7,9,11,13,21} (the generator's decoy shift set; NaN if dno missing)
  mx_fs_first_neg   dno in -SET (mirror; true-copy number noise is sign-symmetric)
  mx_fs_any_pos     some S1 number n is missing from the vendor while the vendor has n+k, k in SET (NaN if a side has no numbers)
  mx_fs_any_neg     same with n-k
  mx_fs_all_eq      S1 number set == vendor number set (NaN if a side has no numbers)
  mx_fs_n_miss      number of S1 numbers missing from the vendor (NaN if a side has no numbers)
  mx_rw_add_max     max role score of the vendor-added name tokens (NaN if none has a score)
  mx_rw_add_min     min role score of the vendor-added name tokens
  mx_rw_drop_max    max role score (dropped-token instrument) of the S1 tokens missing from the vendor

Role score of a token t, per country, label-free ("address instrument"): among near-duplicate pairs on the same street
(street equal and non-empty; if a street is missing: non-numeric address-token Jaccard >= 0.6), count the pairs where t is
ADDED by the vendor with the vendor house number = S1 number + k (k in SET, nS) vs with the same number (n0):
    score(t) = log2( ((nS + 0.5) / NS) / ((n0 + 0.5) / N0) ),   kept when n0 + nS >= MINC.
High = decoy-only word (appears on shifted-number copies), about 0 = dual-use / uniform noise, negative = true-copy noise.
The same instrument on DROPPED tokens (S1 token missing from the vendor) gives the drop score. It is computed on the
rows of the table being featurised (train rows: US and India separately; France test rows: France), without labels.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import polars as pl

SET = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
NSET = [-k for k in SET]
STOP = ["and", "of", "the", "de", "des", "du", "la", "le", "les", "et", "d", "l", "en", "a", "au", "aux", "&", "y", "an"]
MINC = 30
FEATS = ["mx_fs_dno", "mx_fs_first_pos", "mx_fs_first_neg", "mx_fs_any_pos", "mx_fs_any_neg", "mx_fs_all_eq",
         "mx_fs_n_miss", "mx_rw_add_max", "mx_rw_add_min", "mx_rw_drop_max"]
_T0 = time.time()


def log(m):
    print(f"[{time.time() - _T0:7.1f}s] {m}", flush=True)


def load_side(paths, ids: pl.Series) -> pl.DataFrame:
    e = pl.element()
    cols = ["entity_id", "country", "name_core", "name_translit_tokens", "addr_numbers", "addr_street_number",
            "addr_street", "addr_tokens_translit", "raw_address"]
    lf = pl.concat([pl.scan_parquet(p).select(cols) for p in paths], how="diagonal_relaxed")
    lf = lf.join(pl.DataFrame({"entity_id": ids.unique()}).lazy(), on="entity_id", how="semi")
    return lf.select(
        "entity_id",
        pl.col("country").fill_null("").str.to_lowercase().alias("country"),
        pl.col("name_core").fill_null("").alias("core"),
        pl.col("name_translit_tokens").list.eval(e.filter(~e.is_in(STOP) & (e.str.len_chars() > 0))).list.unique().alias("tok"),
        pl.col("addr_numbers").list.eval(e.str.extract(r"(\d+)", 1).cast(pl.Int64, strict=False)).list.drop_nulls().list.unique().alias("nums"),
        pl.col("addr_street_number").fill_null("").str.extract(r"^(\d+)", 1).cast(pl.Int64, strict=False).alias("num"),
        pl.col("addr_street").fill_null("").alias("street"),
        pl.col("addr_tokens_translit").list.eval(e.filter(~e.str.contains(r"\d"))).list.unique().alias("atok"),
        (pl.col("raw_address").fill_null("").str.strip_chars().str.len_chars() == 0).alias("aempty"),
    ).collect()


def describe(pairs: pl.DataFrame, S: pl.DataFrame, V: pl.DataFrame) -> pl.DataFrame:
    """pairs: _r, s1_id, cand_id -> descriptors (row order kept)."""
    P = (pairs.join(S.rename({c: c + "_1" for c in S.columns if c != "entity_id"}), left_on="s1_id", right_on="entity_id", how="left")
         .join(V.rename({c: c + "_2" for c in V.columns if c != "entity_id"}), left_on="cand_id", right_on="entity_id", how="left")
         .sort("_r"))
    st_eq = (pl.col("street_1") != "") & (pl.col("street_1") == pl.col("street_2"))
    st_miss = (pl.col("street_1") == "") | (pl.col("street_2") == "")
    inter = pl.col("atok_1").list.set_intersection("atok_2").list.len()
    union = pl.col("atok_1").list.set_union("atok_2").list.len()
    jac = pl.when(union > 0).then(inter / union).otherwise(0.0)
    P = P.with_columns(
        dno=(pl.col("num_2") - pl.col("num_1")),
        near=(st_eq | (st_miss & (jac >= 0.6))).fill_null(False),
        add=pl.col("tok_2").list.set_difference("tok_1"),
        drop=pl.col("tok_1").list.set_difference("tok_2"),
        miss=pl.col("nums_1").list.set_difference("nums_2"),
        nn1=pl.col("nums_1").list.len(), nn2=pl.col("nums_2").list.len(),
    )
    both = (pl.col("nn1") > 0) & (pl.col("nn2") > 0)
    P = P.with_columns(
        all_eq=pl.when(both).then((pl.col("miss").list.len() == 0) & (pl.col("nn1") == pl.col("nn2"))).otherwise(None),
        n_miss=pl.when(both).then(pl.col("miss").list.len()).otherwise(None),
    )
    # any-number shift relation: S1 number n missing from the vendor, vendor number v, d = v - n
    m = P.filter(both & (pl.col("miss").list.len() > 0)).select("_r", "miss", "nums_2")
    j = (m.select("_r", "miss").explode("miss").join(m.select("_r", "nums_2").explode("nums_2"), on="_r")
         .with_columns(d=pl.col("nums_2") - pl.col("miss")))
    fl = j.group_by("_r").agg(any_pos=pl.col("d").is_in(SET).any(), any_neg=pl.col("d").is_in(NSET).any())
    P = P.join(fl, on="_r", how="left").with_columns(
        any_pos=pl.when(both).then(pl.col("any_pos").fill_null(False)).otherwise(None),
        any_neg=pl.when(both).then(pl.col("any_neg").fill_null(False)).otherwise(None),
    ).sort("_r")
    return P.select("_r", "s1_id", "cand_id", "country_1", "dno", "near", "add", "drop", "all_eq", "n_miss", "any_pos",
                    "any_neg", "core_1", "core_2", "aempty_2")


def roles(P: pl.DataFrame) -> pl.DataFrame:
    """per-country token role scores from near-duplicate same-street pairs (label-free)."""
    B = P.filter(pl.col("near") & (pl.col("dno").is_in(SET) | (pl.col("dno") == 0))).select(
        pl.col("country_1").alias("country"), (pl.col("dno") != 0).alias("sh"), "add", "drop")
    NN = B.group_by("country").agg(N0=(~pl.col("sh")).sum(), NS=pl.col("sh").sum())
    out = []
    for kind in ("add", "drop"):
        g = (B.select("country", "sh", kind).explode(kind).drop_nulls(kind).rename({kind: "t"})
             .group_by("country", "t").agg(n0=(~pl.col("sh")).sum(), nS=pl.col("sh").sum())
             .join(NN, on="country")
             .with_columns(score=(((pl.col("nS") + 0.5) / pl.col("NS")) / ((pl.col("n0") + 0.5) / pl.col("N0"))).log(2))
             .filter((pl.col("n0") + pl.col("nS")) >= MINC)
             .with_columns(pl.lit(kind).alias("kind")))
        out.append(g)
    R = pl.concat(out).select("country", "kind", "t", "n0", "nS", "N0", "NS", pl.col("score").cast(pl.Float32))
    return R


def role_feats(P: pl.DataFrame, R: pl.DataFrame) -> pl.DataFrame:
    ra = R.filter(pl.col("kind") == "add").select("country", "t", "score")
    rd = R.filter(pl.col("kind") == "drop").select("country", "t", "score")
    a = (P.select("_r", pl.col("country_1").alias("country"), "add").explode("add").rename({"add": "t"})
         .join(ra, on=["country", "t"], how="inner").group_by("_r")
         .agg(mx_rw_add_max=pl.col("score").max(), mx_rw_add_min=pl.col("score").min()))
    d = (P.select("_r", pl.col("country_1").alias("country"), "drop").explode("drop").rename({"drop": "t"})
         .join(rd, on=["country", "t"], how="inner").group_by("_r").agg(mx_rw_drop_max=pl.col("score").max()))
    return P.select("_r").join(a, on="_r", how="left").join(d, on="_r", how="left").sort("_r")


def side_table(P: pl.DataFrame, R: pl.DataFrame) -> pl.DataFrame:
    f32 = pl.Float32
    base = P.select(
        "_r", "s1_id", "cand_id",
        pl.col("dno").cast(f32).alias("mx_fs_dno"),
        pl.when(pl.col("dno").is_null()).then(None).otherwise(pl.col("dno").is_in(SET)).cast(f32).alias("mx_fs_first_pos"),
        pl.when(pl.col("dno").is_null()).then(None).otherwise(pl.col("dno").is_in(NSET)).cast(f32).alias("mx_fs_first_neg"),
        pl.col("any_pos").cast(f32).alias("mx_fs_any_pos"), pl.col("any_neg").cast(f32).alias("mx_fs_any_neg"),
        pl.col("all_eq").cast(f32).alias("mx_fs_all_eq"), pl.col("n_miss").cast(f32).alias("mx_fs_n_miss"),
    )
    rf = role_feats(P, R)
    return base.join(rf, on="_r", how="left").sort("_r").select(["_r", "s1_id", "cand_id"] + FEATS)


def cmd_side(a) -> int:
    keys = pl.read_parquet(a.cands, columns=["s1_id", "cand_id"]).with_row_index("_r").with_columns(pl.col("_r").cast(pl.Int64))
    N = keys.height
    if a.universe:
        U = pl.read_parquet(a.universe, columns=["s1_id"]).unique()
        rows = keys.join(U, on="s1_id", how="semi")
    else:
        rows = keys
    del keys
    log(f"{a.cands}: {N:,} rows -> {rows.height:,} rows to featurise ({rows['s1_id'].n_unique():,} S1)")
    nd = a.norm_dir
    ids = rows.select("s1_id").unique().sort("s1_id")
    nch = max(1, int(np.ceil(rows.height / a.chunk_rows)))
    ids = ids.with_columns((pl.int_range(pl.len()) % nch).alias("_c"))
    rows = rows.join(ids, on="s1_id")
    parts = []
    for c in range(nch):
        rc = rows.filter(pl.col("_c") == c).drop("_c")
        S = load_side([os.path.join(nd, f"{a.s1_table}.parquet")], rc["s1_id"])
        V = load_side([os.path.join(nd, f"{t.strip()}.parquet") for t in a.pool_tables.split(",")], rc["cand_id"])
        parts.append(describe(rc, S, V))
        log(f"chunk {c + 1}/{nch}: {rc.height:,} rows, S1 {S.height:,}, vendors {V.height:,}")
        del S, V, rc
    P = pl.concat(parts).sort("_r")
    del parts, rows
    log(f"described {P.height:,} pairs; near-dup {P['near'].sum():,}; dno==0 {(P['dno'] == 0).sum():,}; "
        f"dno in +SET {P['dno'].is_in(SET).sum():,}; dno in -SET {P['dno'].is_in(NSET).sum():,}")
    R = roles(P)
    R.write_parquet(a.roles_out)
    for c in R["country"].unique().sort().to_list():
        x = R.filter((pl.col("country") == c) & (pl.col("kind") == "add")).sort("score", descending=True)
        log(f"roles[{c}] add: {x.height} tokens (N0 {x['N0'][0] if x.height else 0:,}, NS {x['NS'][0] if x.height else 0:,}); "
            f"top: {', '.join(f'{t}:{s:.1f}' for t, s in zip(x['t'].head(12), x['score'].head(12)))}; "
            f"bottom: {', '.join(f'{t}:{s:.1f}' for t, s in zip(x['t'].tail(8), x['score'].tail(8)))}")
    T = side_table(P, R)
    assert T.height == P.height
    T.write_parquet(a.out, compression="zstd")
    log(f"wrote {a.out}: {T.height:,} rows; null share: " + ", ".join(f"{c}={T[c].null_count() / max(T.height, 1):.3f}" for c in FEATS))
    log("means: " + ", ".join(f"{c}={T[c].mean():.4f}" for c in FEATS))
    if a.desc_out:
        P.select("_r", "s1_id", "cand_id", "country_1", "dno", "near", "add", "drop", "all_eq", "any_pos", "any_neg",
                 "core_1", "core_2", "aempty_2").write_parquet(a.desc_out)
        log(f"wrote descriptors {a.desc_out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("side")
    s.add_argument("--cands", required=True)
    s.add_argument("--norm-dir", required=True)
    s.add_argument("--s1-table", default="s1")
    s.add_argument("--pool-tables", default="s2,s3")
    s.add_argument("--universe", default=None)
    s.add_argument("--roles-out", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--desc-out", default=None)
    s.add_argument("--chunk-rows", type=int, default=2_500_000)
    a = ap.parse_args()
    if a.cmd == "side":
        return cmd_side(a)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
