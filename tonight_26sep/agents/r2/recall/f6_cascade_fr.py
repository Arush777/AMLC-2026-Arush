# Same as f6_cascade.py for F6's FRANCE matcher (core_noce: p >= 0.60, margin 0), stage-1 = listwise pnull of the core-name
# bge reranker (bg_core pool_ce) over the vendor's full list. Labelled analog: the same matcher on US/IN HOLD (+D_v decoys).
import polars as pl
from f6_cascade import listwise, decide_m, hold_F, keep, M
V = pl.read_parquet(f"{M}/lgbm_france_core_noce/v_scores.parquet")
ce = pl.read_parquet(f"{M}/reranker_bg_core/pool_ce.parquet")
V = V.join(ce, on=["qi", "di"], how="left")
print("rows", V.height, "with core score", V["ce"].is_not_null().mean())
V = listwise(V.filter(pl.col("ce").is_not_null()))
n = V.filter(pl.col("grp") == "HOLD").group_by("di").agg(n=(pl.col("label") == 1).sum())
for t, m in [(0.60, 0.0), (0.5, 0.3)]:
    D0 = decide_m(V, t, m); F0 = hold_F(D0, n); k0 = D0.select("qi", "di")
    print(f"France matcher on US/IN HOLD, rule p>={t} margin {m}: baseline F0.5 raw {F0[0]:.5f} weighted {F0[1]:.5f}")
    for name, rule in [("pn>=1e-4", ("r", 0, 1e-4)), ("pn>=1e-3", ("r", 0, 1e-3)), ("pn>=0.01", ("r", 0, 0.01)), ("top1|pn>=1e-3", ("r", 1, 1e-3))]:
        Vk = keep(V, rule); D = decide_m(Vk, t, m); F = hold_F(D, n)
        ch = D.select("qi", "di").join(k0, on=["qi", "di"], how="anti").height + k0.join(D.select("qi", "di"), on=["qi", "di"], how="anti").height
        print(f"   {name:16s} rows kept {Vk.height / V.height:.3f}, decision changes {ch:,}, F0.5 {F[0]:.5f} ({F[0]-F0[0]:+.6f}) weighted ({F[1]-F0[1]:+.6f})")
