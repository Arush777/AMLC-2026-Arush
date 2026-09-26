# Cascade check for the planned final US/IN decision (f6plus combiner A hybrid) on F6's labelled HOLD (IDX universe):
# stage-1 = F6's bge listwise pnull on the FULL list; survivors = pnull >= tau [OR zone record & bge rank <= 3].
# Hybrid decision: zone records -> combiner p (t .65, m .40); others -> F6 p (t .50, m .30); joint caps 5 S2 / 6 S3.
# Measures decision changes vs the unpruned hybrid and F0.5 (retrieved-truth n; raw + decoy-weighted).
import polars as pl
from f6_cascade import listwise, hold_F, M, R
V = pl.read_parquet(f"{M}/lgbm_us_india_f_bg_spec/v_scores.parquet").rename({"p": "p6"})
ce = pl.read_parquet(f"{M}/reranker_bgerr_full/pool_ce.parquet")
V = listwise(V.join(ce, on=["qi", "di"], how="left").filter(pl.col("ce").is_not_null()))
z = V.sort(["qi", "pn"], descending=[False, True]).with_columns(k=pl.col("pn").cum_count().over("qi"))
z = z.filter(pl.col("k") == 1).select("qi", pn1="pn").join(z.filter(pl.col("k") == 2).select("qi", pn2="pn"), on="qi", how="left").with_columns(pl.col("pn2").fill_null(0.0))
z = z.with_columns(zone=((pl.col("pn1") >= 0.001) & (pl.col("pn1") < 0.999)) | ((pl.col("pn1") >= 0.3) & (pl.col("pn1") - pl.col("pn2") < 0.5)))
A = pl.read_parquet(f"{R}/../f6plus/work/hold_newp_A.parquet").rename({"p": "pA"})
X = A.join(V, on=["qi", "di"], how="inner").join(z.select("qi", "zone"), on="qi", how="left")
print(f"IDX rows {A.height:,}, joined {X.height:,}; zone records {X.filter('zone')['qi'].n_unique():,} of {X['qi'].n_unique():,}", flush=True)
def hybrid(P):
    P = P.with_columns(pd=pl.when(pl.col("zone")).then(pl.col("pA")).otherwise(pl.col("p6")))
    srt = P.sort(["qi", "pd"], descending=[False, True]).with_columns(_k=pl.col("pd").cum_count().over("qi"))
    b = srt.filter(pl.col("_k") == 1).join(srt.filter(pl.col("_k") == 2).select("qi", _p2=pl.col("pd")), on="qi", how="left").with_columns(pl.col("_p2").fill_null(0.0))
    t = pl.when(pl.col("zone")).then(0.65).otherwise(0.50); m = pl.when(pl.col("zone")).then(0.40).otherwise(0.30)
    b = b.filter((pl.col("pd") >= t) & (pl.col("pd") - pl.col("_p2") >= m)).with_columns(_r=pl.col("pd").rank("ordinal", descending=True).over(["di", "src"]))
    return b.filter(((pl.col("src") == 2) & (pl.col("_r") <= 5)) | ((pl.col("src") == 3) & (pl.col("_r") <= 6))).select("qi", "di", "label", "grp")
n = X.filter(pl.col("grp") == "HOLD").group_by("di").agg(n=(pl.col("label") == 1).sum())
D0 = hybrid(X); F0 = hold_F(D0, n); k0 = D0.select("qi", "di")
tp_all = X.filter(pl.col("label") == 1).height
print(f"unpruned hybrid: {D0.height:,} accepted, F0.5 raw {F0[0]:.5f} weighted {F0[1]:.5f}")
for tau in [1e-4, 1e-3]:
    for z3 in [False, True]:
        e = pl.col("pn") >= tau
        if z3: e = e | (pl.col("zone") & (pl.col("r") <= 3))
        Xk = X.filter(e); D = hybrid(Xk); F = hold_F(D, n)
        ch_add = D.select("qi", "di").join(k0, on=["qi", "di"], how="anti").height; ch_rm = k0.join(D.select("qi", "di"), on=["qi", "di"], how="anti").height
        print(f"tau {tau:g}{' | zone top-3' if z3 else '':13s}: rows kept {Xk.height / X.height:.3f}, true pairs kept {Xk.filter(pl.col('label') == 1).height / tp_all:.5f}, "
              f"decisions +{ch_add} / -{ch_rm}, F0.5 {F[0]:.5f} ({F[0] - F0[0]:+.6f}) weighted ({F[1] - F0[1]:+.6f})", flush=True)
