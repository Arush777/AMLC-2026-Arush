# India-rehearsal gate: add key pairs to the rehearsal selection (india_q35_sel.parquet `sel`, 0.96755) with the
# France merge rules (existing selections first, one parent per vendor, cap 11 per S1); macro F0.5 with real labels.
import polars as pl
from base import *
SEL = f"{W}/agents/ideas/judges_scratch/india_q35_sel.parquet"
_cache = {}
def base():
    if "d" not in _cache:
        d = pl.read_parquet(SEL, columns=["s1_id", "cand_id", "label", "sel"]).with_columns(s1=s1i("s1_id"), v=vi("cand_id"))
        g = pl.read_parquet(f"{W}/f2/data/pairs.parquet").select(s1=s1i("a"), v=vi("b")).join(d.select("s1").unique(), on="s1", how="semi")
        _cache["d"], _cache["g"] = d, g
    return _cache["d"], _cache["g"]
def f05(selected, g, S1):
    """selected: (s1, v) pairs; g: all true pairs of the universe; S1: universe S1 ids."""
    t = selected.join(g.with_columns(y=pl.lit(1)), on=["s1", "v"], how="left").with_columns(pl.col("y").fill_null(0))
    per = S1.join(t.group_by("s1").agg(k=pl.len(), tp=pl.col("y").sum()), on="s1", how="left").join(g.group_by("s1").agg(nt=pl.len()), on="s1", how="left").fill_null(0)
    f = pl.when(pl.col("nt") == 0).then((pl.col("k") == 0).cast(pl.Float64)).when(pl.col("k") == 0).then(0.0).otherwise(5 * pl.col("tp") / (4 * pl.col("k") + pl.col("nt")))
    per = per.with_columns(f=f)
    return per["f"].mean(), per["tp"].sum() / max(1, per["k"].sum()), per["tp"].sum() / max(1, per["nt"].sum()), per["k"].sum()
def merge(sel, add, cap=11):
    """existing selections first; then additions (vendor not already used; cap per S1)."""
    new = pl.concat([sel.select("s1", "v").with_columns(o=pl.lit(0)), add.select("s1", "v").with_columns(o=pl.lit(1))]).unique(["s1", "v"], keep="first", maintain_order=True)
    new = new.unique("v", keep="first", maintain_order=True)
    new = new.with_columns(r=pl.int_range(pl.len()).over("s1")).filter(pl.col("r") < cap).drop("r")
    return new
def gate(keypairs, name, only_outside=True):
    d, g = base()
    S1 = d.select("s1").unique()
    kp = keypairs.select("s1", "v").unique().join(S1, on="s1", how="semi")
    cand = d.select("s1", "v")
    if only_outside:
        kp = kp.join(cand, on=["s1", "v"], how="anti")
    sel = d.filter("sel").select("s1", "v")
    kp = kp.join(sel, on=["s1", "v"], how="anti")
    f0, p0, r0, n0 = f05(sel, g, S1)
    new = merge(sel, kp)
    added = new.filter(pl.col("o") == 1)
    f1, p1, r1, n1 = f05(new.select("s1", "v"), g, S1)
    prec_add = added.join(g.with_columns(y=pl.lit(1)), on=["s1", "v"], how="left")["y"].fill_null(0).mean() if added.height else float("nan")
    print(f"[rehearsal] {name} ({'outside cands only' if only_outside else 'all non-selected'}): key pairs {kp.height:,}, added {added.height:,} "
          f"(precision {prec_add:.3f}); F0.5 {f0:.5f} -> {f1:.5f} ({f1 - f0:+.5f}); P {p0:.4f}->{p1:.4f} R {r0:.4f}->{r1:.4f}", flush=True)
    return f1 - f0, added.height, prec_add
