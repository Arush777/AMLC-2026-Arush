# Cascade on F6's US/IN candidate lists: stage-1 = F6's listwise bge-reranker-v2-m3 score (bgerr_full `ce`, computed on the
# full retrieval list -> rank/pnull are stage-1 features); survivors are fed to F6's LightGBM + vendor rule (p>=.5, p-p2>=.3,
# caps 5 S2/6 S3), with p2 recomputed among survivors. HOLD (labels): decision changes and F0.5 (n = retrieved true pairs per
# S1, lin estimator with F6's decoy weight). Test: survivors per S1 and retention of F6's selected US/IN pairs.
import sys, numpy as np, polars as pl
from base import *
M = f"{W}/f6/models"
W_D = 2.2930537 / (1.2151 * 0.5)
def listwise(C):
    return C.with_columns(r=pl.col("ce").rank("ordinal", descending=True).over("qi"),
                          pn=(pl.col("ce").exp() / (pl.col("ce").exp().sum().over("qi") + 1.0)),
                          gap=(pl.col("ce").max().over("qi") - pl.col("ce")))
def decide_m(P, t=0.5, m=0.3, cap2=5, cap3=6):
    srt = P.sort(["qi", "p"], descending=[False, True])
    k = srt.with_columns(_k=pl.col("p").cum_count().over("qi"))
    best = k.filter(pl.col("_k") == 1).join(k.filter(pl.col("_k") == 2).select("qi", _p2=pl.col("p")), on="qi", how="left")
    best = best.with_columns(pl.col("_p2").fill_null(0.0)).filter((pl.col("p") >= t) & (pl.col("p") - pl.col("_p2") >= m))
    best = best.with_columns(_r=pl.col("p").rank("ordinal", descending=True).over(["di", "src"]))
    return best.filter(((pl.col("src") == 2) & (pl.col("_r") <= cap2)) | ((pl.col("src") == 3) & (pl.col("_r") <= cap3))).select("qi", "di", "label", "grp", "country")
def f05(tp, fp, n):
    npred = tp + fp
    P = np.where(npred > 0, tp / np.maximum(npred, 1e-12), 0.); R = np.where(n > 0, tp / np.maximum(n, 1), 0.)
    F = np.where(P + R > 0, 1.25 * P * R / np.maximum(.25 * P + R, 1e-12), 0.)
    return np.where(n == 0, (npred == 0).astype(float), F)
def hold_F(D, n):
    a = D.group_by("di").agg(tp=(pl.col("label") == 1).sum(), xd=((pl.col("label") == 0) & (pl.col("grp") == "D_v")).sum(), xo=((pl.col("label") == 0) & (pl.col("grp") == "HOLD")).sum())
    T = n.join(a, on="di", how="left").fill_null(0)
    tp, nn, xd, xo = (T[c].to_numpy().astype(float) for c in ("tp", "n", "xd", "xo"))
    return f05(tp, xd + xo, nn).mean(), f05(tp, W_D * xd + xo, nn).mean()
RULES = {"all": None, "top1": ("r", 1, None), "top2": ("r", 2, None), "top1|pn>=0.01": ("r", 1, 0.01), "top1|pn>=0.02": ("r", 1, 0.02),
         "top1|pn>=0.05": ("r", 1, 0.05), "top2|pn>=0.01": ("r", 2, 0.01), "pn>=0.01": ("r", 0, 0.01), "pn>=0.001": ("r", 0, 0.001),
         "pn>=1e-4": ("r", 0, 1e-4), "top1|pn>=1e-3": ("r", 1, 1e-3), "(top1&pn>=1e-4)|pn>=0.01": "combo"}
def keep(C, rule):
    if rule is None: return C
    if rule == "combo": return C.filter(((pl.col("r") == 1) & (pl.col("pn") >= 1e-4)) | (pl.col("pn") >= 0.01))
    _, r, t = rule
    e = pl.col("r") <= r
    if t is not None: e = e | (pl.col("pn") >= t)
    return C.filter(e)
if __name__ == "__main__":
    V = pl.read_parquet(f"{M}/lgbm_us_india_f_bg_spec/v_scores.parquet")
    ce = pl.read_parquet(f"{M}/reranker_bgerr_full/pool_ce.parquet")
    V = V.join(ce, on=["qi", "di"], how="left")
    print("HOLD/D_v rows", V.height, "with bge score", V["ce"].is_not_null().mean(), flush=True)
    V = listwise(V.filter(pl.col("ce").is_not_null()))
    n = V.filter(pl.col("grp") == "HOLD").group_by("di").agg(n=(pl.col("label") == 1).sum())
    D0 = decide_m(V); F0 = hold_F(D0, n)
    k0 = D0.select("qi", "di")
    # test side
    s1m = pl.read_parquet(f"{R}/work/test_dmap.parquet"); qm = pl.read_parquet(f"{R}/work/test_qmap.parquet")
    cty = pl.read_parquet(f"{R}/work/test_s1.parquet", columns=["s1", "country"])
    T = pl.read_parquet(f"{M}/reranker_bgerr_full/test_ce.parquet").join(qm, on="qi").join(s1m, on="di").join(cty, on="s1").filter(pl.col("country") != "france")
    T = listwise(T)
    nS1 = cty.filter(pl.col("country") != "france").height
    f6 = pl.read_csv(f"{W}/amlc-scored/submissions/matching_results_0.98725.tsv", separator="\t", quote_char=None, infer_schema=False)
    f6 = f6.filter(pl.col("matched_entity_ids").is_not_null() & (pl.col("matched_entity_ids") != "")).select(s1=s1i("source1_entity_id"), v=pl.col("matched_entity_ids").str.split(",")).explode("v").with_columns(v=vi("v"))
    f6 = f6.join(cty.filter(pl.col("country") != "france"), on="s1", how="semi")
    print(f"HOLD baseline (all candidates): F0.5 raw {F0[0]:.5f} / decoy-weighted {F0[1]:.5f}; test US/IN S1 {nS1:,}, F6 selected US/IN pairs {f6.height:,}")
    for name, rule in RULES.items():
        Vk = keep(V, rule); D = decide_m(Vk); F = hold_F(D, n)
        ch = D.select("qi", "di").join(k0, on=["qi", "di"], how="anti").height + k0.join(D.select("qi", "di"), on=["qi", "di"], how="anti").height
        Tk = keep(T, rule)
        ret = f6.join(Tk.select("s1", "v"), on=["s1", "v"], how="semi").height / f6.height
        inT = f6.join(T.select("s1", "v"), on=["s1", "v"], how="semi").height / f6.height
        print(f"{name:26s} HOLD rows kept {Vk.height / V.height:.3f}, decision changes {ch:,}, F0.5 {F[0]:.5f} ({F[0]-F0[0]:+.5f}) weighted {F[1]:.5f} ({F[1]-F0[1]:+.5f}) | "
              f"test cands/S1 US+IN {Tk.height / nS1:.2f} (US {Tk.filter(pl.col('country')=='us').height / cty.filter(pl.col('country')=='us').height:.2f}, IN {Tk.filter(pl.col('country')=='india').height / cty.filter(pl.col('country')=='india').height:.2f}); "
              f"F6 selected pairs retained {ret:.5f} (of {inT:.5f} in test_ce)", flush=True)
