"""Label-free France dashboard for one or more pair_probs files (s1_id, cand_id, raw, cal, selected).

    python dash.py --desc work/desc_fr_test.parquet --roles work/roles_fr_test.parquet NAME=path.parquet [NAME2=...]

Counts (per file): pairs/S1, empty-S1 share, k histogram, selected pairs by address cell (near-duplicate same street:
same number / vendor number = S1 + k (k in SET) / S1 - k (mirror)), the mirror meter sel(+k) - sel(-k) (true-copy number
noise is sign-symmetric, so the excess estimates accepted shifted decoys), the same on any-number coverage, decoy-role
words (role score >= 2) added at +k / at the same number, and unique-name empty-address acceptance.
"""
import json
import sys

import polars as pl

SET = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
NSET = [-k for k in SET]


def main():
    args = sys.argv[1:]
    desc = roles = None
    files = []
    i = 0
    while i < len(args):
        if args[i] == "--desc":
            desc = args[i + 1]; i += 2
        elif args[i] == "--roles":
            roles = args[i + 1]; i += 2
        else:
            n, p = args[i].split("=", 1); files.append((n, p)); i += 1
    D = pl.read_parquet(desc, columns=["s1_id", "cand_id", "dno", "near", "add", "any_pos", "any_neg", "core_1", "core_2",
                                       "aempty_2"])
    R = pl.read_parquet(roles).filter(pl.col("kind") == "add").select("t", "score")
    dec = set(R.filter(pl.col("score") >= 2.0)["t"].to_list())
    noise = set(R.filter(pl.col("score") <= -0.5)["t"].to_list())
    m = D.select("s1_id", "core_1").unique().group_by("core_1").len().rename({"len": "m"})
    D = D.join(m, on="core_1", how="left").with_columns(
        pos=pl.col("near") & pl.col("dno").is_in(SET),
        neg=pl.col("near") & pl.col("dno").is_in(NSET),
        same=pl.col("near") & (pl.col("dno") == 0),
        apos=pl.col("near") & pl.col("any_pos").fill_null(False) & ~pl.col("any_neg").fill_null(False),
        aneg=pl.col("near") & pl.col("any_neg").fill_null(False) & ~pl.col("any_pos").fill_null(False),
        decw=pl.col("add").list.eval(pl.element().is_in(list(dec))).list.any().fill_null(False),
        noisew=pl.col("add").list.eval(pl.element().is_in(list(noise))).list.any().fill_null(False),
        uniq_a0=pl.col("aempty_2") & (pl.col("core_1") == pl.col("core_2")) & (pl.col("m") == 1),
    )
    n_s1 = D["s1_id"].n_unique()
    base = {"n_s1": n_s1, "cells_total": {c: int(D[c].sum()) for c in ["same", "pos", "neg", "apos", "aneg", "uniq_a0"]},
            "decoy_words": sorted(dec), "n_noise_words": len(noise)}
    out = {"_base": base}
    rows = []
    for name, p in files:
        P = pl.read_parquet(p, columns=["s1_id", "cand_id", "cal", "selected"])
        X = D.join(P, on=["s1_id", "cand_id"], how="inner")
        S = X.filter(pl.col("selected"))
        k = P.filter(pl.col("selected")).group_by("s1_id").len().rename({"len": "k"})
        nsel = int(P["selected"].sum())
        hist = k.group_by(pl.col("k").clip(upper_bound=6)).agg(pl.len().alias("n")).sort("k")
        h = {int(a): int(b) for a, b in zip(hist["k"], hist["n"])}
        empty = 1 - k.height / n_s1
        r = {
            "pairs_per_s1": nsel / n_s1, "empty_share": empty,
            "k_hist(1..6+)/S1": {kk: v / n_s1 for kk, v in h.items()},
            "sel_same_num": int(S["same"].sum()), "sel_pos_k": int(S["pos"].sum()), "sel_neg_k": int(S["neg"].sum()),
            "mirror_excess": int(S["pos"].sum() - S["neg"].sum()),
            "mirror_excess_anynum": int(S["apos"].sum() - S["aneg"].sum()),
            "sel_pos_k_decoyword": int((S["pos"] & S["decw"]).sum()),
            "sel_same_decoyword": int((S["same"] & S["decw"]).sum()),
            "sel_any_decoyword": int(S["decw"].sum()),
            "sel_same_noiseword": int((S["same"] & S["noisew"]).sum()),
            "uniq_a0_accept": float(X.filter(pl.col("uniq_a0"))["selected"].mean()),
            "uniq_a0_n": int(X.filter(pl.col("uniq_a0")).height),
            "per_k_pos": {k_: int((S["near"] & (S["dno"] == k_)).sum()) for k_ in SET},
            "per_k_neg": {k_: int((S["near"] & (S["dno"] == -k_)).sum()) for k_ in SET},
        }
        out[name] = r
        rows.append((name, r))
    print(json.dumps(base["cells_total"]), "decoy words:", len(dec), "noise words:", len(noise))
    hdr = ["pairs/S1", "empty", "sel_same", "sel_+k", "sel_-k", "mirror", "mirror_any", "+k&decw", "same&decw", "any_decw",
           "same&noisew", "uniqA0"]
    print(f"{'file':28s} " + " ".join(f"{h:>10s}" for h in hdr))
    for name, r in rows:
        v = [f"{r['pairs_per_s1']:.4f}", f"{r['empty_share']:.4f}", r["sel_same_num"], r["sel_pos_k"], r["sel_neg_k"],
             r["mirror_excess"], r["mirror_excess_anynum"], r["sel_pos_k_decoyword"], r["sel_same_decoyword"],
             r["sel_any_decoyword"], r["sel_same_noiseword"], f"{r['uniq_a0_accept']:.4f}"]
        print(f"{name:28s} " + " ".join(f"{str(x):>10s}" for x in v))
    for name, r in rows:
        print(name, "per +k:", r["per_k_pos"], " per -k:", r["per_k_neg"], " k-hist:",
              {a: round(b, 4) for a, b in r["k_hist(1..6+)/S1"].items()})
    if "--json" in sys.argv:
        pass
    return out


if __name__ == "__main__":
    o = main()
    json.dump(o, open("/home/arush/amlc_ws/agents/r2/fr_features/work/dash_last.json", "w"), indent=1)
