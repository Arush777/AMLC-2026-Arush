# France additions from recall keys, merged against a France decision set (existing selections first, one parent per
# vendor, cap 11 per S1). Writes out/adds_<name>_<variant>.parquet (s1_id, cand_id, key, in_w50) and prints the
# expected France F0.5 change (per-S1 exact enumeration; selected pairs assumed true, added pair true w.p. p).
import sys, os, itertools, polars as pl, numpy as np
from base import *
os.makedirs(f"{R}/out", exist_ok=True)
FR = pl.read_parquet(f"{W}/f2/data/t1_france.parquet").select(s1=s1i("entity_id"))
NFR = FR.height
def key_pairs():
    A = pl.read_parquet(f"{R}/work/keyA_test_af.parquet").filter((pl.col("country") == "france") & (pl.col("ntok") == 1) & pl.col("num_sub"))
    A = A.select("s1", "v", "inw", key=pl.lit("A_rename_uniqaddr"))
    B = pl.read_parquet(f"{R}/work/keyBCD_test.parquet").filter((pl.col("country") == "france") & (pl.col("key") == "BL")).select("s1", "v", "inw", key=pl.lit("BL_legalform"))
    f6c = pl.read_parquet(f"{R}/work/f6_cands.parquet").join(FR, on="s1", how="semi").with_columns(inf6=pl.lit(True))
    K = pl.concat([A, B]).unique(["s1", "v"], keep="first")
    return K.join(f6c, on=["s1", "v"], how="left").with_columns(pl.col("inf6").fill_null(False))
def load_sub(path):
    d = pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False).rename({"source1_entity_id": "s1_id", "matched_entity_ids": "m"})
    d = d.with_columns(s1=s1i("s1_id")).join(FR, on="s1", how="semi").filter(pl.col("m").is_not_null() & (pl.col("m") != ""))
    return d.select("s1", v=pl.col("m").str.split(",")).explode("v").with_columns(v=vi("v"))
def f05(tp, npred, nt):
    if nt == 0: return 1.0 if npred == 0 else 0.0
    if tp == 0: return 0.0
    return 5 * tp / (4 * npred + nt)
def exp_delta(sel, add, p):
    n = sel.group_by("s1").agg(n=pl.len())
    a = add.group_by("s1").agg(a=pl.len()).join(n, on="s1", how="left").with_columns(pl.col("n").fill_null(0))
    tot = 0.0
    for (aa, nn), cnt in a.group_by("a", "n").agg(c=pl.len()).select(pl.struct("a", "n"), "c").iter_rows():
        pass
    g = a.group_by("a", "n").agg(c=pl.len())
    for aa, nn, cnt in g.iter_rows():
        ev = 0.0
        for bits in itertools.product([0, 1], repeat=aa):
            t = sum(bits); w = np.prod([p if b else 1 - p for b in bits])
            ev += w * (f05(nn + t, nn + aa, nn + t) - f05(nn, nn, nn + t))
        tot += cnt * ev
    return tot / NFR
def run(name, path, variants=("outside_w50", "all_nonselected"), keys=("A_rename_uniqaddr",), P=(0.85, 0.95, 0.99)):
    sel = load_sub(path).select("s1", "v")
    K = key_pairs().filter(pl.col("key").is_in(list(keys)))
    already = K.join(sel, on=["s1", "v"], how="semi").height
    empty0 = NFR - sel["s1"].n_unique()
    print(f"== {name}: France pairs {sel.height:,} ({sel.height / NFR:.3f}/S1), empty S1 {empty0 / NFR:.4f}; key pairs {K.height:,}, already selected {already:,}")
    res = {}
    for var in variants:
        k = K if var == "all_nonselected" else K.filter(~pl.col("inw"))
        k = k.join(sel, on=["s1", "v"], how="anti")
        new = pl.concat([sel.with_columns(o=pl.lit(0)), k.select("s1", "v").with_columns(o=pl.lit(1))]).unique(["s1", "v"], keep="first", maintain_order=True)
        new = new.unique("v", keep="first", maintain_order=True).with_columns(r=pl.int_range(pl.len()).over("s1")).filter(pl.col("r") < 11)
        add = new.filter(pl.col("o") == 1).select("s1", "v").join(K, on=["s1", "v"], how="left")
        ests = [exp_delta(sel, add, p) for p in P]
        to_empty = add.join(sel.select("s1").unique(), on="s1", how="anti")["s1"].n_unique()
        out = add.select(s1_id=s12str("s1"), cand_id=v2str("v"), key="key", in_w50="inw", in_f6cands="inf6")
        fn = f"{R}/out/adds_{name}_{var}.parquet"; out.write_parquet(fn)
        print(f"   {var:16s}: add {add.height:,} pairs ({add.filter(pl.col('inw')).height:,} in w50 / {add.filter(~pl.col('inw')).height:,} outside; "
              f"{to_empty:,} to S1 empty before); exp dFrance p={P[1]}: {ests[1]:+.5f} (p={P[0]}: {ests[0]:+.5f}, p={P[2]}: {ests[2]:+.5f}) "
              f"-> dLB {0.1498 * ests[1]:+.6f}  file {fn}", flush=True)
        res[var] = (add.height, ests)
    return res
if __name__ == "__main__":
    S = f"{W}/heur/subs"
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        run(name, path)
