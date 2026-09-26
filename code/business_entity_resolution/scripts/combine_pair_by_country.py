"""Build a submission PAIR (matching_results.tsv + candidate_pairs.tsv) by taking, per country, the rows of one
pipeline run: countries in --override-countries come from the override run (its matching AND candidate rows),
every other S1 from the base run. Rows follow test_source1.tsv order. Checks per row that matches are a subset of
candidates, prints per-country stats, then runs the official validator on both files (with --check-ids).

    python scripts/combine_pair_by_country.py \
        --base-matching B/matching_results.tsv --base-candidates B/candidate_pairs.tsv \
        --override-matching O/matching_results.tsv --override-candidates O/candidate_pairs.tsv \
        --override-countries France --test-dir /data/amlc/raw/dataset/test \
        --validator /data/amlc/raw/utils/validate_submission.py --out-dir OUT
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys

import polars as pl


def read_tsv(path: str, col: str) -> pl.DataFrame:
    d = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0, truncate_ragged_lines=True)
    d = d.rename({d.columns[0]: "source1_entity_id", d.columns[1]: col})
    return d.select(pl.col("source1_entity_id").str.strip_chars(), pl.col(col).fill_null("").str.strip_chars())


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-matching", required=True)
    ap.add_argument("--base-candidates", required=True)
    ap.add_argument("--override-matching", required=True)
    ap.add_argument("--override-candidates", required=True)
    ap.add_argument("--override-countries", required=True, help="comma list, e.g. France")
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--validator", default=None)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    s1 = pl.read_csv(os.path.join(a.test_dir, "test_source1.tsv"), separator="\t", quote_char=None,
                     infer_schema_length=0, columns=["entity_id", "country"])
    s1 = s1.select(pl.col("entity_id").str.strip_chars().alias("source1_entity_id"), "country").with_row_index("_r")
    over = set(c.strip() for c in a.override_countries.split(",") if c.strip())
    s1 = s1.with_columns(pl.col("country").is_in(list(over)).alias("_ov"))
    bm, bc = read_tsv(a.base_matching, "matched_entity_ids"), read_tsv(a.base_candidates, "candidate_entity_ids")
    om, oc = read_tsv(a.override_matching, "matched_entity_ids"), read_tsv(a.override_candidates, "candidate_entity_ids")
    base = bm.join(bc, on="source1_entity_id", how="full", coalesce=True)
    ovr = om.join(oc, on="source1_entity_id", how="full", coalesce=True)
    need_ovr = s1.filter(pl.col("_ov")).select("source1_entity_id")
    missing = need_ovr.join(ovr, on="source1_entity_id", how="anti").height
    if missing:
        print(f"ERROR: {missing:,} override-country S1 ids have no row in the override files", file=sys.stderr)
        return 1
    rows = pl.concat([
        s1.filter(~pl.col("_ov")).join(base, on="source1_entity_id", how="left"),
        s1.filter(pl.col("_ov")).join(ovr, on="source1_entity_id", how="left"),
    ]).sort("_r").with_columns(pl.col("matched_entity_ids").fill_null(""), pl.col("candidate_entity_ids").fill_null(""))
    m_list = pl.col("matched_entity_ids").str.split(",").list.eval(pl.element().filter(pl.element() != ""))
    c_list = pl.col("candidate_entity_ids").str.split(",").list.eval(pl.element().filter(pl.element() != ""))
    rows = rows.with_columns(m_list.alias("_m"), c_list.alias("_c"))
    rows = rows.with_columns(pl.col("_m").list.set_difference("_c").list.len().alias("_not_in_cands"))
    bad = rows.filter(pl.col("_not_in_cands") > 0)
    stats = rows.group_by("country").agg(
        pl.len().alias("S1"), (pl.col("_m").list.len() == 0).mean().round(5).alias("empty_share"),
        pl.col("_m").list.len().sum().alias("matched_pairs"), (pl.col("_m").list.len().mean()).round(4).alias("matches_per_S1"),
        (pl.col("_c").list.len().mean()).round(2).alias("cands_per_S1"), pl.col("_not_in_cands").sum().alias("matches_not_in_cands"),
        pl.col("_ov").first().alias("from_override")).sort("country")
    print(stats)
    if bad.height:
        print(f"WARNING: {bad.height:,} S1 rows have matches outside their candidates", file=sys.stderr)
    mpath, cpath = os.path.join(a.out_dir, "matching_results.tsv"), os.path.join(a.out_dir, "candidate_pairs.tsv")
    rows.select("source1_entity_id", "matched_entity_ids").write_csv(mpath, separator="\t", quote_style="never")
    rows.select("source1_entity_id", "candidate_entity_ids").write_csv(cpath, separator="\t", quote_style="never")
    print(f"wrote {mpath} ({rows.height:,} rows) md5 {md5(mpath)}")
    print(f"wrote {cpath} ({rows.height:,} rows) md5 {md5(cpath)}")
    if a.validator:
        r = subprocess.run([sys.executable, a.validator, "--matching", mpath, "--candidate", cpath, "--test-dir", a.test_dir,
                            "--check-ids"], capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-2000:])
        print(f"validator rc={r.returncode}")
        return r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
