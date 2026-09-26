"""LOCO evaluation for the mechanism-feature study: prior-matched decode + held-out FP/TP in generator cells.

    python mech_loco_eval.py --mx-table CANDS_WITH_MX.parquet --out-dir DIR RUN_DIR [RUN_DIR ...]

For every LOCO run dir (src.train_matcher --holdout-country X):
  * exp26/loco_ablate/prior_match.process(): headline s=0 (reproduces metrics.json), label-free prior-matched
    logit shifts (targets = the run's own training-country OOF decode: empty rate, matches per non-empty S1,
    pairs per S1), oracle grid (diagnostic only);
  * decode the held-out rows at s=0 and at each prior-matched s (expected-F0.5 + one-parent, as prior_match),
    join the pairs with the label-free mx_* columns and count held-out FP / TP / FN per generator cell:
    mx_cat_swap (any address, and same street+number A1), +1 added high-ratio word, decoy-signature number shift
    on the same street, legal-form swap, ...
Held-out labels are used only for reporting.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, "/data/amlc/exp26/loco_ablate")
sys.path.insert(0, "/data/amlc/code")
import prior_match as pm  # noqa: E402
from src.decode import decode_arrays  # noqa: E402
from src.normalize import country_key  # noqa: E402
from src.train_matcher import one_parent  # noqa: E402

CELLS = {
    "cat_swap (1 frequent category word -> another, any address)": pl.col("mx_cat_swap") == 1,
    "cat_swap & A1 same street+number": (pl.col("mx_cat_swap") == 1) & (pl.col("mx_arel") == 1),
    "N5 1 token replaced (not typo), A1": (pl.col("mx_nrel") == 5) & (pl.col("mx_arel") == 1),
    "N2 +1 word, added ratio > 2 (injected-looking)": (pl.col("mx_nrel") == 2) & (pl.col("mx_add_ratio") > 2),
    "N2 +1 word, added ratio <= 2 (content word)": (pl.col("mx_nrel") == 2) & (pl.col("mx_add_ratio") <= 2),
    "A2 same street, decoy-signature number shift": (pl.col("mx_arel") == 2) & (pl.col("mx_num_shift_sig") == 1),
    "A2 same street, shift 1-2": (pl.col("mx_arel") == 2) & (pl.col("mx_num_shift_small") == 1),
    "legal swapped": pl.col("mx_legal") == 3,
    "legal added": pl.col("mx_legal") == 1,
    "N7 no shared token": pl.col("mx_nrel") == 7,
}


def selection(ctx: pm.Ctx, s: float) -> np.ndarray:
    p = ctx.cal if s == 0 else 1 / (1 + np.exp(-(ctx.lg + s)))
    r = decode_arrays(ctx.s1c, p, method="expected_f", min_prob=0.0, max_k=None, n_jobs=ctx.n_jobs)
    return one_parent(r.selected, ctx.pc, p)


def cell_counts(rows: pl.DataFrame) -> list:
    out = []
    for name, cond in CELLS.items():
        d = rows.filter(cond.fill_null(False))
        out.append({"cell": name, "cands": d.height, "true": int(d["label"].sum()),
                    "sel": int(d["sel"].sum()), "TP": int((d["sel"] & (d["label"] == 1)).sum()),
                    "FP": int((d["sel"] & (d["label"] == 0)).sum()), "FN": int((~d["sel"] & (d["label"] == 1)).sum())})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--mx-table", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-jobs", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    mx = (pl.scan_parquet(a.mx_table).filter(pl.col("mx_arel").is_not_null())
          .select(["s1_id", "cand_id"] + [c for c in pl.scan_parquet(a.mx_table).collect_schema().names() if c.startswith("mx_")])
          .collect().unique(["s1_id", "cand_id"], keep="first"))
    print(f"mx rows {mx.height:,}", flush=True)
    summary = []
    for rd in a.run_dirs:
        name = os.path.basename(os.path.normpath(rd))
        res = pm.process(rd, a.n_jobs, a.out_dir)
        m = json.load(open(os.path.join(rd, "metrics.json")))
        holdout = country_key(m["config"]["holdout_country"])
        universe, matched = pm.evaluated_universe(m)
        truth = {s: set(v or ()) for s, v in zip(matched["s1_id"].to_list(), matched["matched"].to_list())}
        grp = dict(zip(universe["s1_id"].to_list(), universe["ck"].to_list()))
        oof = pl.read_parquet(os.path.join(rd, "oof.parquet"), columns=["s1_id", "cand_id", "label", "cal", "fold"])
        ev_rows = oof.filter(pl.col("fold") == -1)
        ctx = pm.Ctx(ev_rows, {k: v for k, v in truth.items() if grp[k] == holdout}, a.n_jobs, name)
        base = ev_rows.select("s1_id", "cand_id", "label").join(mx, on=["s1_id", "cand_id"], how="left", maintain_order="left")
        assert base.height == ev_rows.height
        cover = base["mx_arel"].is_not_null().mean()
        shifts = {"s0": 0.0}
        for crit, r in res["prior_matched"].items():
            shifts[f"prior_{crit}"] = float(r["s"])
        rec = {"run": name, "holdout": holdout, "mx_coverage": cover, "f05": {}, "cells": {}}
        for tag, s in shifts.items():
            sel = selection(ctx, s)
            rows = base.with_columns(pl.Series("sel", sel))
            rec["f05"][tag] = ctx.run(s)["f05"]
            rec["cells"][tag] = cell_counts(rows)
            print(f"\n== {name} held-out {holdout}  decode {tag} (s={s:+.4f})  F0.5 {rec['f05'][tag]:.5f}  "
                  f"(mx coverage of held-out rows {cover:.4f})")
            print(pl.DataFrame(rec["cells"][tag]))
        summary.append(rec)
        json.dump(rec, open(os.path.join(a.out_dir, f"{name}_cells.json"), "w"), indent=1)
    print("\nSUMMARY")
    for r in summary:
        cs = {t: [c for c in r["cells"][t] if c["cell"].startswith("cat_swap (")][0] for t in r["cells"]}
        print(r["run"], {t: round(v, 5) for t, v in r["f05"].items()},
              {t: (c["FP"], c["TP"]) for t, c in cs.items()}, "(cat_swap FP, TP)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
