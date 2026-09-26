"""France side of the mechanism-feature study (exp26/mech).

    python mech_france.py prep    -> t1_france.parquet (predict --s1 list), filepairs_cands.parquet (France pairs of our
                                     0.9812 file U Anupam's file, as a pseudo candidate table for scripts/mech_features.py)
    python mech_france.py report --probs PAIR_PROBS --run-dir TRAIN_RUN [--prior CRIT] [--tag NAME]
                                  -> France diagnostics vs the 0.9812 file and Anupam's file + submission TSV(s) in subs/

report:
  * new France selection = the `selected` column of src.predict --save-probs (expected-F0.5 + one-parent), and, with
    --prior CRIT (empty_rate | pairs_per_s1 | matches_per_nonempty), a label-free prior-matched variant: France logits
    shifted by s so that the France statistic equals the same statistic of the training run's own OOF decode
    (all evaluated train S1, s = 0), then decoded the same way;
  * per file: France empty rate, pairs per S1, matches per non-empty S1, accepted mx_cat_swap pairs (any address and
    A1 same street+number), address x name cell counts (mx_arel x mx_nrel) and generator sub-cells;
  * submission = US/IN rows of the 0.9812 file + new France rows, same row order; validator --check-ids; md5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import polars as pl

sys.path.insert(0, "/data/amlc/code")
sys.path.insert(0, "/data/amlc/exp26/loco_ablate")
R = "/data/amlc"
M = f"{R}/exp26/mech"
OURS = f"{R}/cmp/pf/matching_results_ce_USIN_refFR.tsv"
ANU = f"{R}/cmp/anupam_0982.tsv"
FXA = ["A0 vendor addr empty", "A1 same street+number", "A2 same street, other number", "A3 same street, number missing",
       "A4 vendor no street, same city", "A5 other street, same city", "A6 other city/unknown"]
FXN = ["N0 identical", "N1 legal-form-only diff", "N2 +1 token added", "N3 -1 token dropped", "N4 1 token typo-replaced",
       "N5 1 token replaced by different word", "N6 2+ changes, shares tokens", "N7 no shared token"]
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(60); pl.Config.set_tbl_cols(20)


def france_ids() -> pl.DataFrame:
    return (pl.read_parquet(f"{R}/parquet/t1.parquet", columns=["rn", "entity_id", "country"])
            .filter(pl.col("country").str.to_lowercase() == "france").sort("rn"))


def tsv_pairs(path: str, fr: pl.DataFrame) -> pl.DataFrame:
    d = pl.read_csv(path, separator="\t", schema_overrides={"source1_entity_id": pl.Utf8, "matched_entity_ids": pl.Utf8})
    d = d.rename({"source1_entity_id": "s1_id", "matched_entity_ids": "m"}).join(fr.select(pl.col("entity_id").alias("s1_id")), on="s1_id")
    return (d.with_columns(pl.col("m").fill_null("").str.split(",")).explode("m").rename({"m": "cand_id"})
            .with_columns(pl.col("cand_id").str.strip_chars()).filter(pl.col("cand_id") != "").unique(["s1_id", "cand_id"])
            .select("s1_id", "cand_id"))


def prep() -> None:
    fr = france_ids()
    fr.select("entity_id", "rn").write_parquet(f"{M}/t1_france.parquet")
    p = pl.concat([tsv_pairs(OURS, fr), tsv_pairs(ANU, fr)]).unique().with_columns(pl.lit("france").alias("country"))
    p.write_parquet(f"{M}/filepairs_cands.parquet")
    print(f"France S1 {fr.height:,}; union of France pairs (0.9812 file U Anupam) {p.height:,}")


def file_stats(sel: pl.DataFrame, n_s1: int) -> dict:
    per = sel.group_by("s1_id").len()
    ne = per.height
    return {"n_s1": n_s1, "pairs": sel.height, "empty_rate": 1 - ne / n_s1, "pairs_per_s1": sel.height / n_s1,
            "matches_per_nonempty": sel.height / max(ne, 1)}


def decode_stats(ids_all: list, s1c, pc, lg, s: float, n_jobs: int):
    from src.decode import decode_arrays
    from src.train_matcher import one_parent
    p = 1 / (1 + np.exp(-(lg + s)))
    r = decode_arrays(s1c, p, method="expected_f", min_prob=0.0, max_k=None, n_jobs=n_jobs)
    return one_parent(r.selected, pc, p)


def train_target(run_dir: str, n_jobs: int) -> dict:
    """prior_match-style target: the training run's OOF decode (s = 0) over all its evaluated S1."""
    import prior_match as pm
    m = json.load(open(os.path.join(run_dir, "metrics.json")))
    universe, matched = pm.evaluated_universe(m)
    truth = {s: set(v or ()) for s, v in zip(matched["s1_id"].to_list(), matched["matched"].to_list())}
    oof = pl.read_parquet(os.path.join(run_dir, "oof.parquet"), columns=["s1_id", "cand_id", "label", "cal", "fold"])
    if m["config"].get("holdout_country"):
        oof = oof.filter(pl.col("fold") >= 0)
        from src.normalize import country_key
        h = country_key(m["config"]["holdout_country"])
        grp = dict(zip(universe["s1_id"].to_list(), universe["ck"].to_list()))
        truth = {k: v for k, v in truth.items() if grp[k] != h}
    ctx = pm.Ctx(oof, truth, n_jobs, "train_oof")
    r = ctx.run(0.0)
    return {k: r[k] for k in ("f05", "empty_rate", "pairs_per_s1", "matches_per_nonempty")} | {"n_s1": len(truth)}


def cells(sel: pl.DataFrame, mx: pl.DataFrame) -> pl.DataFrame:
    d = sel.join(mx, on=["s1_id", "cand_id"], how="left")
    return d


def report(a) -> None:
    fr = france_ids()
    n_fr = fr.height
    fr_ids = fr.select(pl.col("entity_id").alias("s1_id"))
    # mx for every France pair we may count: w50 France cands (c) U pairs of the two reference files
    mxc = pl.read_parquet(a.mx_cands)
    mxc = mxc.select(["s1_id", "cand_id"] + [c for c in mxc.columns if c.startswith("mx_")])
    mxf = pl.read_parquet(a.mx_filepairs)
    mxf = mxf.select(["s1_id", "cand_id"] + [c for c in mxf.columns if c.startswith("mx_")])
    mx = pl.concat([mxc, mxf.join(mxc.select("s1_id", "cand_id"), on=["s1_id", "cand_id"], how="anti")]).unique(["s1_id", "cand_id"])
    print(f"mx pairs available: {mx.height:,} (w50 France cands {mxc.height:,} + file-only pairs)")
    pp = pl.read_parquet(a.probs).join(fr_ids, on="s1_id", how="semi")
    sels = {"ours_0.9812": tsv_pairs(OURS, fr), "anupam_0.982": tsv_pairs(ANU, fr),
            f"new_{a.tag}_s0": pp.filter(pl.col("selected")).select("s1_id", "cand_id")}
    shift_info = {}
    if a.prior:
        tgt = train_target(a.run_dir, a.n_jobs)
        print(f"train OOF target ({a.run_dir}, s=0): {tgt}")
        ids = pp["s1_id"].to_numpy()
        s1c = np.unique(ids, return_inverse=True)[1]
        pc = np.unique(pp["cand_id"].to_numpy(), return_inverse=True)[1]
        c = np.clip(pp["cal"].to_numpy().astype(np.float64), 1e-7, 1 - 1e-7)
        lg = np.log(c / (1 - c))

        def stat(s):
            sel = decode_stats(None, s1c, pc, lg, s, a.n_jobs)
            d = pp.filter(pl.Series(sel)).select("s1_id", "cand_id")
            return file_stats(d, n_fr)[a.prior], d

        grid = [round(x, 2) for x in np.arange(-3.0, 1.5001, 0.25)]
        vals = [(s, stat(s)[0] - tgt[a.prior]) for s in grid]
        br = [(x, y, fx, fy) for (x, fx), (y, fy) in zip(vals[:-1], vals[1:]) if fx == 0 or fx * fy < 0]
        if not br:
            s_best = min(vals, key=lambda v: abs(v[1]))[0]
            note = "no crossing; nearest grid point"
        else:
            lo, hi, flo, fhi = min(br, key=lambda b: min(abs(b[0]), abs(b[1])))
            for _ in range(10):
                mid = (lo + hi) / 2
                fm = stat(mid)[0] - tgt[a.prior]
                if flo * fm <= 0:
                    hi, fhi = mid, fm
                else:
                    lo, flo = mid, fm
            s_best = lo if abs(flo) <= abs(fhi) else hi
            note = f"bisection [{lo:.4f},{hi:.4f}]"
        v, d = stat(s_best)
        sels[f"new_{a.tag}_prior_{a.prior}"] = d
        shift_info = {"criterion": a.prior, "target": tgt, "s": s_best, "france_value": v, "note": note,
                      "grid": {str(s): round(f + tgt[a.prior], 5) for s, f in vals}}
        print(f"PRIOR-MATCH France [{a.prior}] target {tgt[a.prior]:.4f} -> s {s_best:+.4f}  France {v:.4f} ({note})")
    # ---- diagnostics
    rows = []
    for name, sel in sels.items():
        st = file_stats(sel, n_fr)
        d = cells(sel, mx)
        cov = d["mx_arel"].is_not_null().mean()
        st.update({"file": name, "mx_coverage": round(cov, 5),
                   "cat_swap": int((d["mx_cat_swap"] == 1).sum()),
                   "cat_swap_A1": int(((d["mx_cat_swap"] == 1) & (d["mx_arel"] == 1)).sum()),
                   "A2_sig_shift": int(((d["mx_arel"] == 2) & (d["mx_num_shift_sig"] == 1)).sum()),
                   "A2_shift_1_2": int(((d["mx_arel"] == 2) & (d["mx_num_shift_small"] == 1)).sum()),
                   "N2_add_ratio_gt2": int(((d["mx_nrel"] == 2) & (d["mx_add_ratio"] > 2)).sum()),
                   "N2_add_ratio_le2": int(((d["mx_nrel"] == 2) & (d["mx_add_ratio"] <= 2)).sum()),
                   "legal_swapped": int((d["mx_legal"] == 3).sum()), "N7_no_shared": int((d["mx_nrel"] == 7).sum())})
        rows.append(st)
    S = pl.DataFrame(rows).select("file", "n_s1", "pairs", "empty_rate", "pairs_per_s1", "matches_per_nonempty", "mx_coverage",
                                  "cat_swap", "cat_swap_A1", "A2_sig_shift", "A2_shift_1_2", "N2_add_ratio_gt2",
                                  "N2_add_ratio_le2", "legal_swapped", "N7_no_shared")
    print("\n### France files (invariant targets: ~5.7% empty, ~3.37 pairs/S1)")
    print(S.with_columns(pl.col(pl.Float64).round(4)))
    # address x name cells, side by side
    cc = None
    for name, sel in sels.items():
        d = cells(sel, mx).group_by("mx_arel", "mx_nrel").len().rename({"len": name})
        cc = d if cc is None else cc.join(d, on=["mx_arel", "mx_nrel"], how="full", coalesce=True)
    cc = cc.fill_null(0).sort("mx_arel", "mx_nrel").with_columns(
        pl.col("mx_arel").map_elements(lambda i: FXA[i][:2] if i is not None else "--", return_dtype=pl.Utf8).alias("A"),
        pl.col("mx_nrel").map_elements(lambda i: FXN[i] if i is not None else "(no mx)", return_dtype=pl.Utf8).alias("N"))
    cc = cc.select(["A", "N"] + list(sels))
    print("\n### address x name cells (selected France pairs)")
    print(cc)
    out = {"summary": S.to_dicts(), "cells": cc.to_dicts(), "prior": shift_info}
    os.makedirs(f"{M}/subs", exist_ok=True)
    json.dump(out, open(f"{M}/france_report_{a.tag}.json", "w"), indent=1, default=str)
    cc.write_csv(f"{M}/france_cells_{a.tag}.csv")
    # ---- submissions
    for name, sel in sels.items():
        if not name.startswith("new_"):
            continue
        pr = pp.join(sel, on=["s1_id", "cand_id"], how="semi").sort(["s1_id", "cal"], descending=[False, True])
        mp = dict(pr.group_by("s1_id", maintain_order=True).agg(pl.col("cand_id").str.join(",")).iter_rows())
        path = f"{M}/subs/matching_results_ce_USIN_{name[4:]}FR.tsv"
        n_fr_rows = 0
        with open(OURS, encoding="utf-8") as fi, open(path, "w", encoding="utf-8") as fo:
            fo.write(fi.readline())
            frs = set(fr["entity_id"].to_list())
            for line in fi:
                s1 = line.split("\t", 1)[0].strip()
                if s1 in frs:
                    line = f"{s1}\t{mp.get(s1, '')}\n"
                    n_fr_rows += 1
                fo.write(line)
        md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
        print(f"\nwrote {path}: {n_fr_rows:,} France rows replaced; md5 {md5}", flush=True)
        rc = subprocess.run([sys.executable, f"{R}/raw/utils/validate_submission.py", "--matching", path,
                             "--test-dir", f"{R}/raw/dataset/test", "--check-ids"], capture_output=True, text=True)
        print(f"validator rc={rc.returncode}\n{rc.stdout[-1500:]}{rc.stderr[-800:]}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "report"])
    ap.add_argument("--probs")
    ap.add_argument("--run-dir")
    ap.add_argument("--mx-cands", default=f"{M}/cands_fr_test_mx.parquet")
    ap.add_argument("--mx-filepairs", default=f"{M}/filepairs_mx.parquet")
    ap.add_argument("--prior", default=None, choices=[None, "empty_rate", "pairs_per_s1", "matches_per_nonempty"])
    ap.add_argument("--tag", default="mx")
    ap.add_argument("--n-jobs", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "prep":
        prep()
    else:
        report(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
