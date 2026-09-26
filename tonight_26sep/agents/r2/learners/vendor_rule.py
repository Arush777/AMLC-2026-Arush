"""Vendor-centric (F6-style) decision rule vs our S1-centric exact expected-F0.5 decoder, on the same probabilities.

F6 rule: each vendor goes to its best candidate S1 if p >= t and p - p2 >= m (p2 = the vendor's second-best S1 prob among
the evaluated rows, 0 if none); per S1 keep at most 5 S2 / 6 S3 (by p). Evaluated with harness.score_mask (macro F0.5
over all universe S1 of the part, gt file). Input: an l2_oof.parquet of l2_stack.py (cal = level 1, cal2 = level 2).
"""
import sys

import numpy as np
import polars as pl

sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/learners")
import harness  # noqa: E402


def vendor_rule(d: pl.DataFrame, pcol: str, t: float, m: float, caps=(5, 6)) -> np.ndarray:
    x = d.select("s1_id", "cand_id", pl.col(pcol).alias("p")).with_row_index("_i")
    x = x.sort(["cand_id", "p"], descending=[False, True])
    x = x.with_columns((pl.int_range(pl.len()).over("cand_id")).alias("_r"),
                       pl.col("p").shift(-1).over("cand_id").fill_null(0.0).alias("_p2"))
    x = x.with_columns(((pl.col("_r") == 0) & (pl.col("p") >= t) & ((pl.col("p") - pl.col("_p2")) >= m)).alias("_sel"))
    x = x.filter(pl.col("_sel")).with_columns(pl.col("cand_id").str.starts_with("S2-").alias("_s2"))
    x = x.with_columns(pl.col("p").rank("ordinal", descending=True).over(["s1_id", "_s2"]).alias("_k"))
    x = x.filter(pl.when(pl.col("_s2")).then(pl.col("_k") <= caps[0]).otherwise(pl.col("_k") <= caps[1]))
    sel = np.zeros(d.height, dtype=bool)
    sel[x["_i"].to_numpy()] = True
    return sel


def main(path):
    o = pl.read_parquet(path)
    for part, flt in (("India (held out)", pl.col("fold") == -1), ("US OOF", pl.col("fold") >= 0)):
        d = o.filter(flt)
        if d.height == 0:
            continue
        ev = harness.Evaluator(d, n_jobs=12)
        for pcol in ("cal", "cal2"):
            p = d[pcol].to_numpy()
            f, sel_dec, _, _ = ev.f05(p)
            out = [f"decoder {f:.5f}"]
            for t, m in ((0.5, 0.3), (0.5, 0.0), (0.4, 0.2), (0.6, 0.3)):
                s = vendor_rule(d, pcol, t, m)
                out.append(f"rule(t={t},m={m}) {float(ev.score_mask(s).mean()):.5f}")
            s = vendor_rule(d, pcol, 0.5, 0.3) | sel_dec
            s = harness.one_parent_mask(s, ev.cand_codes, p)
            out.append(f"union(dec, rule .5/.3)+1p {float(ev.score_mask(s).mean()):.5f}")
            s = vendor_rule(d, pcol, 0.5, 0.3) & sel_dec
            out.append(f"intersection {float(ev.score_mask(s).mean()):.5f}")
            print(f"[{part}] {pcol}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
