import sys; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, numpy as np, p2
W="/home/arush/amlc_ws/agents/r2/f6plus/work"; M="/home/arush/amlc_ws/f6/models"
V = pl.read_parquet(f"{M}/lgbm_us_india_f_bg_spec/v_scores.parquet")
E = p2.Evaluator(V); Vx = E.Vx
def add_ce(X, name, path):
    C = pl.read_parquet(path).select("qi", "di", pl.col("ce").cast(pl.Float32).alias(name))
    X = X.join(C, on=["qi", "di"], how="left")
    return X.with_columns(pl.col(name).rank("ordinal", descending=True).over("qi").cast(pl.Int16).alias(f"{name}_rank"),
        (pl.col(name).max().over("qi") - pl.col(name)).alias(f"{name}_gap"),
        (pl.col(name).exp() / (pl.col(name).exp().sum().over("qi") + 1.0)).alias(f"{name}_pnull"))
# NOTE: F6 computed rank/gap/pnull over the record's FULL candidate list (before IDX shrink). Use full V for CE derived feats.
X = V.select("qi","di","src","label","grp","country","p")
for nm, d in (("ce2","reranker_bgerr_full"),("ce3","reranker_e5b_name"),("ce4","reranker_e5b_addr")):
    X = add_ce(X, nm, f"{M}/{d}/pool_ce.parquet")
print("null ce2", X["ce2"].null_count(), X.height)
X = X.with_columns(pl.col("p").rank("ordinal", descending=True).over("qi").alias("p_rank"))
X.write_parquet(f"{W}/hold_V_ce.parquet")
Xk = X.join(Vx.select("qi","di"), on=["qi","di"])  # IDX-shrunk rows
# p-zone
top = pl.read_parquet(f"{W}/hold_top.parquet")
pz = top.filter(((pl.col("p") >= 0.005) & (pl.col("p") < 0.995)) | ((pl.col("p") >= 0.5) & pl.col("lowmargin"))).select("qi")
# proxy zone on full V: top-1 by ce2 pnull
t1 = X.filter(pl.col("ce2_rank") == 1).select("qi", pl.col("ce2_pnull").alias("pn1"), pl.col("ce2").alias("l1"))
t2 = X.filter(pl.col("ce2_rank") == 2).select("qi", pl.col("ce2_pnull").alias("pn2"))
T = t1.join(t2, on="qi", how="left").with_columns(pl.col("pn2").fill_null(0.0))
T = T.join(top.select("qi","out"), on="qi", how="inner")
for lo, hi in ((0.001, 0.999), (0.002, 0.998), (0.005, 0.995), (0.0005, 0.9995)):
    z = T.filter(((pl.col("pn1") >= lo) & (pl.col("pn1") < hi)) | ((pl.col("pn1") >= 0.3) & (pl.col("pn1") - pl.col("pn2") < 0.5)))
    cov = pz.join(z.select("qi"), on="qi", how="semi").height / pz.height
    err = T.filter(pl.col("out").is_in(["FN_rejected_top1","FN_outranked","FP_decoy","FP_wrongS1"]))
    ecov = err.join(z.select("qi"), on="qi", how="semi").height / err.height
    print(f"proxy [{lo},{hi}): records {z.height:,} / {T.height:,}; covers p-zone {cov:.4f}; covers errors {ecov:.4f}")
# true S1 rank by ce2 for FN_outranked
fo = top.filter(pl.col("out")=="FN_outranked").select("qi")
tr = Xk.filter(pl.col("label")==1).join(fo, on="qi")
print("FN_outranked: true S1 ce2_rank dist", tr.group_by("ce2_rank").len().sort("ce2_rank").head(6).rows(), "p_rank", tr.group_by("p_rank").len().sort("p_rank").head(6).rows())
