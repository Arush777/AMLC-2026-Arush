"""Per-country summary of a matching_results.tsv and its agreement with a reference file (no labels).

    python scripts/lab_compare.py NEW.tsv REF.tsv [--t1 /data/amlc/parquet/t1.parquet]

Prints per country: S1 rows, empty-row rate, matched pairs (and per S1) for NEW and REF; identical-set share
(share of S1 whose predicted id set is exactly equal, empty==empty counts) and the mean per-S1 F0.5 of NEW scored
against REF as if REF were the truth (empty/empty = 1).
"""
import argparse

import numpy as np
import polars as pl


def load(path):
    d = pl.read_csv(path, separator="\t", quote_char=None, infer_schema_length=0)
    d = d.rename({d.columns[0]: "s1_id", d.columns[1]: "ids"})
    return d.with_columns(pl.col("ids").fill_null("").str.split(",").list.eval(pl.element().filter(pl.element() != ""))
                          .list.sort().alias("ids"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("ref")
    ap.add_argument("--t1", default="/data/amlc/parquet/t1.parquet")
    a = ap.parse_args()
    t1 = pl.read_parquet(a.t1, columns=["entity_id", "country"]).rename({"entity_id": "s1_id"})
    x, y = load(a.new), load(a.ref)
    print(f"rows: new {x.height:,} (unique {x['s1_id'].n_unique():,}), ref {y.height:,}, t1 {t1.height:,}")
    e = t1.join(x.rename({"ids": "a"}), on="s1_id", how="left").join(y.rename({"ids": "b"}), on="s1_id", how="left")
    e = e.with_columns(pl.col("a").fill_null(pl.lit([], dtype=pl.List(pl.Utf8))),
                       pl.col("b").fill_null(pl.lit([], dtype=pl.List(pl.Utf8))))
    e = e.with_columns(pl.col("a").list.len().alias("na"), pl.col("b").list.len().alias("nb"),
                       pl.col("a").list.set_intersection("b").list.len().alias("ni"))
    na, nb, ni = (e[c].to_numpy().astype(float) for c in ("na", "nb", "ni"))
    with np.errstate(invalid="ignore", divide="ignore"):
        f = 1.25 * ni / (1.25 * ni + 0.25 * (nb - ni) + (na - ni))
    f = np.where((na == 0) & (nb == 0), 1.0, np.where((na == 0) | (nb == 0) | (ni == 0), 0.0, f))
    same = (na == nb) & (ni == na)
    e = e.with_columns(pl.Series("f", f), pl.Series("same", same))
    print(f"{'country':8s} {'S1':>9s} | {'new empty%':>10s} {'new pairs':>10s} {'/S1':>5s} | {'ref empty%':>10s} {'ref pairs':>10s} "
          f"{'/S1':>5s} | {'identical%':>10s} {'F0.5 vs ref':>11s}")
    for c in ["US", "India", "France", "ALL"]:
        g = e if c == "ALL" else e.filter(pl.col("country") == c)
        n = g.height
        print(f"{c:8s} {n:9,} | {100 * (g['na'] == 0).mean():10.2f} {int(g['na'].sum()):10,} {g['na'].sum() / n:5.2f} | "
              f"{100 * (g['nb'] == 0).mean():10.2f} {int(g['nb'].sum()):10,} {g['nb'].sum() / n:5.2f} | "
              f"{100 * g['same'].mean():10.2f} {g['f'].mean():11.4f}", flush=True)


if __name__ == "__main__":
    main()
