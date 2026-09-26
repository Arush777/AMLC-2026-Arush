"""Exact address-key blocking (French-aware) for AMLC 2026.

    python -m src.addr_block --norm-dir ROOT/norm_v2 --split train|test --out BLOCK.parquet \
        [--countries france] [--cap 20] [--max-group 400] [--keys exact,pre,suf,stn,cst,sn]

Why: the dense (e5) retrieval misses vendors whose NAME carries no signal (renames such as
'Drexnex' for 'Pastoral Primaire SARL', acronyms 'RA' for 'Roubaix Amicale EURL', domain forms)
but whose ADDRESS is the S1 address. A hash join on a canonical house-level address key finds
them at O(n) cost (no all-pairs comparison): every record gets a handful of string keys, S1 and
pool are joined on equal keys within a country, and each S1 keeps at most --cap candidates.

Keys (country key ck = lowercase country; all fields come from the normalised tables):
  exact  ck | city | number | street_core     house-level key                          (tier 0)
  pre    ck | city | number | first 3 chars of every street_core token   (typo twin, tier 1)
  suf    ck | city | number | last 3 chars of every street_core token    (typo twin, tier 1)
  stn    ck | state | number | street_core    city misspelt / replaced by a neighbour   (tier 1)
  cst    ck | city | street_core, house numbers compatible: one missing, one digit edit
         (11934 -> 1934, 4156 -> 415) or within +-2                                    (tier 2)
  cstx   as cst, strict numbers: one missing, or one digit edit with >= 3 digits      (tier 2)
  sn     ck | street_core | number, only for pairs where a side has no city            (tier 2)
street_core: addr_street tokens (already accent-free, lowercase, abbreviations expanded by
src/normalize.py: r./r -> rue, av -> avenue, bd -> boulevard, ch. -> chemin, all -> allee, imp. ->
impasse, pl -> place, sq -> square, crs -> cours, q./qu -> quai, rte -> route, st -> saint ...)
minus street-type words, directionals and stop words (de, du, des, la, le, les, l, d, the, of ...),
joined without spaces ('jean baptiste' == 'jeanbaptiste'); when nothing is left, the address's
first other number ('#114' for '1612 114th Street, Unit 3'), else the raw street tokens. number: the leading
digits of addr_street_number with leading zeros stripped (normalize.py already removes '#', 'no',
'n°', parentheses and the bis/ter/letter suffix, so '#14' = 'NO. 14' = '(14)' = '014' = '14 bis' =
'14B' = '14E' -> '14').

Crowding: a key shared by more than --max-group pool records is too generic to be a house key
(e.g. a mall or a parse failure) and is skipped for that key type. Every S1 keeps at most --cap
block candidates, ranked by (best key tier, then name similarity rapidfuzz token_set_ratio on
name_core, then cand_id).

Output columns: s1_id, cand_id, country, src ('S2'/'S3'), k_exact, k_fuzzy, k_coarse (bool: which
key tiers produced the pair), blk_kbits (bitmask of the key types, KEY_SPEC), blk_name_sim (float32,
0..100), blk_n_key (pool records sharing the S1's exact key), blk_rank (1..cap within the S1).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import polars as pl

TABLES = {"train": ("s1", "s2", "s3"), "test": ("t1", "t2", "t3")}
KEY_TYPES = ("exact", "pre", "suf", "stn", "cst", "sn")

STREET_TYPES = frozenset("""
road street avenue drive lane boulevard court circle terrace place highway parkway trail square way loop run pike
row walk path alley crossing cove bend marg rue allee impasse chemin route quai cours passage sentier promenade
faubourg residence porte esplanade voie parvis mail montee villa hameau cite rond point lotissement
""".split())
DIRECTIONALS = frozenset("north south east west northeast northwest southeast southwest".split())
STOP_WORDS = frozenset("de du des la le les l d et a au aux en sur sous the of and".split())
DROP_WORDS = sorted(STREET_TYPES | DIRECTIONALS | STOP_WORDS)

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - _T0:8.1f}s] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------
# keys
# ----------------------------------------------------------------------------------------------
def key_frame(norm_path: str, countries: list | None = None, with_names: bool = True) -> pl.DataFrame:
    """One row per record: entity_id, ck, city, state, num, core, tok (list of core tokens) [, name]."""
    cols = ["entity_id", "country", "addr_street_number", "addr_street", "addr_city", "addr_state", "addr_numbers"]
    if with_names:
        cols.append("name_core")
    lf = pl.scan_parquet(norm_path).select(cols)
    if countries:
        lf = lf.filter(pl.col("country").is_in(countries))
    strip0 = lambda e: e.str.extract(r"(\d+)", 1).str.strip_chars_start("0")  # noqa: E731
    lf = lf.with_columns(
        pl.col("entity_id").cast(pl.Utf8),
        pl.col("country").cast(pl.Utf8).fill_null("").alias("ck"),
        pl.col("addr_city").cast(pl.Utf8).fill_null("").str.strip_chars().alias("city"),
        pl.col("addr_state").cast(pl.Utf8).fill_null("").str.strip_chars().alias("state"),
        strip0(pl.col("addr_street_number").cast(pl.Utf8).fill_null("")).fill_null("").alias("_n0"),
        pl.col("addr_street_number").cast(pl.Utf8).fill_null("").str.contains(r"\d").alias("_hasnum"),
        pl.col("addr_street").cast(pl.Utf8).fill_null("").str.split(" ")
          .list.eval(pl.element().filter(pl.element().str.len_chars() > 0)).alias("_all"),
        pl.col("addr_numbers").list.eval(pl.element().str.strip_chars_start("0")).alias("_nums"),
    ).with_columns(
        pl.when(pl.col("_hasnum") & (pl.col("_n0") == "")).then(pl.lit("0")).otherwise(pl.col("_n0")).alias("num"),
        pl.col("_all").list.eval(pl.element().filter(~pl.element().is_in(DROP_WORDS))).alias("_tok"),
    ).with_columns(
        # numbers of the address other than the house number (first occurrence removed): '1612 114th St' -> 114
        pl.when((pl.col("num") != "") & (pl.col("_nums").list.first() == pl.col("num")))
          .then(pl.col("_nums").list.slice(1))           # the house number is normally the first number
          .otherwise(pl.col("_nums")).list.eval(pl.element().filter(pl.element() != "")).alias("_other"),
    ).with_columns(
        # core: content street tokens; else the first other number ('#114' for '114th Street', unit numbers
        # after it are ignored); else all street tokens
        pl.when(pl.col("_tok").list.len() > 0).then(pl.col("_tok"))
          .when(pl.col("_other").list.len() > 0).then(pl.concat_list([pl.lit("#") + pl.col("_other").list.first()]))
          .otherwise(pl.col("_all")).alias("tok"),
    ).with_columns(pl.col("tok").list.join("").alias("core")
    ).drop("_n0", "_hasnum", "_all", "_nums", "_tok", "_other", "country", "addr_street_number", "addr_street",
           "addr_city", "addr_state", "addr_numbers")
    if with_names:
        lf = lf.with_columns(pl.col("name_core").cast(pl.Utf8).fill_null("").alias("name")).drop("name_core")
    return lf.collect()


def add_keys(df: pl.DataFrame) -> pl.DataFrame:
    """Adds k_exact, k_pre, k_suf, k_stn, k_cst, k_sn (null when a needed field is missing)."""
    has_c, has_n, has_s = pl.col("city") != "", pl.col("num") != "", pl.col("core") != ""
    has_st = pl.col("state") != ""
    pre = pl.col("tok").list.eval(pl.element().str.slice(0, 3)).list.join(".")
    suf = pl.col("tok").list.eval(pl.element().str.slice(-3, 3)).list.join(".")
    base = pl.concat_str([pl.col("ck"), pl.col("city"), pl.col("num")], separator="|")
    cat = lambda *xs: pl.concat_str(list(xs), separator="|")  # noqa: E731
    return df.with_columns(
        pl.when(has_c & has_n & has_s).then(cat(base, pl.col("core"))).alias("k_exact"),
        pl.when(has_c & has_n & has_s).then(cat(base, pre)).alias("k_pre"),
        pl.when(has_c & has_n & has_s).then(cat(base, suf)).alias("k_suf"),
        pl.when(has_st & has_n & has_s).then(cat(pl.col("ck"), pl.col("state"), pl.col("num"), pl.col("core")))
          .alias("k_stn"),
        pl.when(has_c & has_s).then(cat(pl.col("ck"), pl.col("city"), pl.col("core"))).alias("k_cst"),
        pl.when(has_n & has_s).then(cat(pl.col("ck"), pl.col("core"), pl.col("num"))).alias("k_sn"),
    )


def load_side(norm_dir: str, tables, countries=None, with_names=True) -> pl.DataFrame:
    parts = []
    for t in tables:
        d = key_frame(os.path.join(norm_dir, f"{t}.parquet"), countries, with_names)
        parts.append(d.with_columns(pl.lit(t.upper().replace("T", "S")).alias("src")))
    return add_keys(pl.concat(parts, how="vertical_relaxed"))


# ----------------------------------------------------------------------------------------------
# blocking
# ----------------------------------------------------------------------------------------------
def _join_on(s1: pl.DataFrame, pool: pl.DataFrame, key: str, max_group: int) -> pl.DataFrame:
    """(s1_id, cand_id, num_1, num_2, city_1, city_2) pairs with equal ``key``; keys shared by > max_group
    pool records are skipped (not a house-level key)."""
    p = pool.filter(pl.col(key).is_not_null())
    big = p.group_by(key).len().filter(pl.col("len") > max_group).select(key)
    p = p.join(big, on=key, how="anti")
    a = s1.filter(pl.col(key).is_not_null()).select(pl.col("entity_id").alias("s1_id"), key,
                                                    pl.col("num").alias("num_1"), pl.col("city").alias("city_1"))
    b = p.select(pl.col("entity_id").alias("cand_id"), key, pl.col("num").alias("num_2"),
                 pl.col("city").alias("city_2"))
    return a.join(b, on=key, how="inner").drop(key)


def num_compatible(n1: pl.Series, n2: pl.Series, workers: int = 3, strict: bool = False) -> np.ndarray:
    """House numbers that a vendor record may carry for the same address: one side missing, equal up to
    one digit edit (dropped / inserted / substituted digit: 11934 -> 1934, 4156 -> 415, 17454 -> 97454)
    or within +-2 (neighbouring number). strict: one side missing, or one digit edit when the longer
    number has >= 3 digits (French house numbers are mostly 1-2 digits, where one edit or +-2 reaches
    the neighbours on a crowded street)."""
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    a = n1.fill_null("").to_list(); b = n2.fill_null("").to_list()
    lev = np.asarray(process.cpdist(a, b, scorer=Levenshtein.distance, workers=workers))
    miss = (n1.fill_null("") == "").to_numpy() | (n2.fill_null("") == "").to_numpy()
    if strict:
        ln = np.maximum(n1.fill_null("").str.len_chars().to_numpy(), n2.fill_null("").str.len_chars().to_numpy())
        return miss | ((lev <= 1) & (ln >= 3))
    i1 = n1.cast(pl.Int64, strict=False).fill_null(-10**9).to_numpy()
    i2 = n2.cast(pl.Int64, strict=False).fill_null(10**9).to_numpy()
    return miss | (lev <= 1) | (np.abs(i1 - i2) <= 2)


# key type -> (join column, tier, output flag, bit)
KEY_SPEC = {"exact": ("k_exact", 0, "k_exact", 1), "pre": ("k_pre", 1, "k_fuzzy", 2), "suf": ("k_suf", 1, "k_fuzzy", 4),
            "stn": ("k_stn", 1, "k_fuzzy", 8), "cst": ("k_cst", 2, "k_coarse", 16), "cstx": ("k_cst", 2, "k_coarse", 32),
            "sn": ("k_sn", 2, "k_coarse", 64)}


def key_pairs(s1: pl.DataFrame, pool: pl.DataFrame, keys=KEY_TYPES, max_group: int = 400,
              workers: int = 3) -> pl.DataFrame:
    """Long table (s1_id, cand_id, kbits): every pair produced by at least one key type, with the bitmask
    of the key types (KEY_SPEC bits) that produced it. No cap yet."""
    parts = []
    for k in keys:
        col, _, _, bit = KEY_SPEC[k]
        j = _join_on(s1, pool, col, max_group)
        n0 = j.height
        if k in ("cst", "cstx"):   # same city + street, house numbers differ but compatible
            j = j.filter(pl.col("num_1") != pl.col("num_2"))
            j = j.filter(pl.Series(num_compatible(j["num_1"], j["num_2"], workers, strict=(k == "cstx"))))
        elif k == "sn":            # same street + number, a side without a city
            j = j.filter((pl.col("city_1") == "") | (pl.col("city_2") == ""))
        parts.append(j.select("s1_id", "cand_id").with_columns(pl.lit(bit, pl.Int16).alias("kbits")))
        log(f"   key {k}: {n0:,} joined, {j.height:,} kept")
    pr = pl.concat(parts).group_by("s1_id", "cand_id").agg(pl.col("kbits").unique().sum().cast(pl.Int16))
    log(f"   union: {pr.height:,} pairs, {pr['s1_id'].n_unique():,} S1")
    return pr


def name_sims(pr: pl.DataFrame, s1: pl.DataFrame, pool: pl.DataFrame, workers: int = 3) -> pl.DataFrame:
    """Adds country, src, blk_name_sim (token_set_ratio of name_core), blk_n_key (pool records sharing
    the S1's exact key)."""
    from rapidfuzz import fuzz, process

    nm1 = s1.select(pl.col("entity_id").alias("s1_id"), pl.col("name").alias("n1"), pl.col("ck").alias("country"),
                    pl.col("k_exact").alias("_ke"))
    nm2 = pool.select(pl.col("entity_id").alias("cand_id"), pl.col("name").alias("n2"), "src")
    pr = pr.join(nm1, on="s1_id", how="left").join(nm2, on="cand_id", how="left")
    sims = process.cpdist(pr["n1"].fill_null("").to_list(), pr["n2"].fill_null("").to_list(),
                          scorer=fuzz.token_set_ratio, workers=workers)
    pr = pr.with_columns(pl.Series("blk_name_sim", np.asarray(sims, dtype=np.float32)))
    nkey = pool.filter(pl.col("k_exact").is_not_null()).group_by("k_exact").len().rename({"k_exact": "_ke",
                                                                                           "len": "blk_n_key"})
    return (pr.join(nkey, on="_ke", how="left").with_columns(pl.col("blk_n_key").fill_null(0).cast(pl.Int32))
              .drop("n1", "n2", "_ke"))


def rank_cap(pr: pl.DataFrame, keys=KEY_TYPES, cap: int = 20) -> pl.DataFrame:
    """Keep the pairs produced by ``keys``; per S1 rank by (best key tier, name similarity desc, cand_id) and
    keep the first ``cap``. Output: s1_id, cand_id, country, src, k_exact, k_fuzzy, k_coarse, blk_kbits,
    blk_name_sim, blk_n_key, blk_rank."""
    mask = sum(KEY_SPEC[k][3] for k in keys)
    pr = pr.with_columns((pl.col("kbits") & mask).alias("blk_kbits")).filter(pl.col("blk_kbits") > 0)
    bits = lambda flag: sum(v[3] for k, v in KEY_SPEC.items() if v[2] == flag)  # noqa: E731
    pr = pr.with_columns(*[((pl.col("blk_kbits") & bits(f)) > 0).alias(f) for f in ("k_exact", "k_fuzzy", "k_coarse")])
    tier = pl.when(pl.col("k_exact")).then(0).when(pl.col("k_fuzzy")).then(1).otherwise(2)
    pr = (pr.with_columns(tier.alias("_tier"))
            .sort(["s1_id", "_tier", "blk_name_sim", "cand_id"], descending=[False, False, True, False])
            .with_columns(pl.int_range(1, pl.len() + 1).over("s1_id").cast(pl.Int16).alias("blk_rank"))
            .filter(pl.col("blk_rank") <= cap))
    return pr.select("s1_id", "cand_id", "country", "src", "k_exact", "k_fuzzy", "k_coarse", "blk_kbits",
                     "blk_name_sim", "blk_n_key", "blk_rank")


def block(s1: pl.DataFrame, pool: pl.DataFrame, keys=KEY_TYPES, cap: int = 20, max_group: int = 400,
          workers: int = 3) -> pl.DataFrame:
    """Address-key block: key_pairs -> name_sims -> rank_cap."""
    pr = key_pairs(s1, pool, keys, max_group, workers)
    return rank_cap(name_sims(pr, s1, pool, workers), keys, cap)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--norm-dir", required=True)
    ap.add_argument("--split", choices=list(TABLES), default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--countries", default="", help="comma-separated country keys (default: all)")
    ap.add_argument("--keys", default=",".join(KEY_TYPES))
    ap.add_argument("--cap", type=int, default=20)
    ap.add_argument("--max-group", type=int, default=400)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    t1, *pool_tabs = TABLES[a.split]
    cs = [c for c in a.countries.split(",") if c] or None
    s1 = load_side(a.norm_dir, [t1], cs)
    pool = load_side(a.norm_dir, pool_tabs, cs)
    log(f"keys: S1 {s1.height:,}, pool {pool.height:,}")
    out = block(s1, pool, [k for k in a.keys.split(",") if k], a.cap, a.max_group, a.workers)
    out.write_parquet(a.out)
    log(f"wrote {a.out}: {out.height:,} pairs, {out['s1_id'].n_unique():,} S1, "
        f"{out.height / max(s1.height, 1):.2f} per S1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
