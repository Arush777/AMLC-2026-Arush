import sys, time; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, numpy as np, p2
V = pl.read_parquet("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet")
E = p2.Evaluator(V); Vx = E.Vx
srt = Vx.sort(["qi", "p"], descending=[False, True]).with_columns(pl.col("p").cum_count().over("qi").alias("k"))
top = srt.filter(pl.col("k") == 1).join(srt.filter(pl.col("k") == 2).select("qi", pl.col("p").alias("p2")), on="qi", how="left").with_columns(pl.col("p2").fill_null(0.0))
hasT = Vx.group_by("qi").agg(pl.col("label").max().alias("hasT"))
# true record? (HOLD grp with true S1 among HOLD S1 = in scoring). A HOLD record's true S1 could be outside candidates
top = top.join(hasT, on="qi")
D0 = p2.decide_m(Vx, 0.5, 0.3)
acc = D0.select("qi", pl.lit(1).alias("acc"))
top = top.join(acc, on="qi", how="left").with_columns(pl.col("acc").fill_null(0))
top = top.with_columns(
    pl.when(pl.col("grp") == "D_v").then(pl.lit("decoy")).otherwise(pl.lit("hold")).alias("rtype"),
    pl.when(pl.col("p") < 0.02).then(pl.lit("a<.02")).when(pl.col("p") < 0.2).then(pl.lit("b<.2")).when(pl.col("p") < 0.5).then(pl.lit("c<.5"))
      .when(pl.col("p") < 0.8).then(pl.lit("d<.8")).when(pl.col("p") < 0.98).then(pl.lit("e<.98")).otherwise(pl.lit("f>=.98")).alias("pbin"),
    ((pl.col("p") - pl.col("p2")) < 0.3).alias("lowmargin"))
# outcome
top = top.with_columns(
    pl.when((pl.col("acc") == 1) & (pl.col("label") == 1)).then(pl.lit("TP"))
      .when((pl.col("acc") == 1) & (pl.col("label") == 0) & (pl.col("grp") == "D_v")).then(pl.lit("FP_decoy"))
      .when((pl.col("acc") == 1) & (pl.col("label") == 0)).then(pl.lit("FP_wrongS1"))
      .when((pl.col("acc") == 0) & (pl.col("label") == 1)).then(pl.lit("FN_rejected_top1"))
      .when((pl.col("acc") == 0) & (pl.col("hasT") == 1)).then(pl.lit("FN_outranked"))
      .otherwise(pl.lit("TN_or_noT")).alias("out"))
pl.Config.set_tbl_rows(100); pl.Config.set_tbl_cols(20)
print(top.group_by("pbin", "lowmargin").agg(pl.len().alias("n"), *[(pl.col("out") == o).sum().alias(o) for o in ["TP","FP_decoy","FP_wrongS1","FN_rejected_top1","FN_outranked"]]).sort("pbin","lowmargin"))
print(top.group_by("out").len().sort("out"))
# pairs count for top-3 per record in zones
for lo, hi in ((0.02, 0.98), (0.01, 0.99), (0.005, 0.995), (0.05, 0.95)):
    z = top.filter(((pl.col("p") >= lo) & (pl.col("p") < hi)) | ((pl.col("p") >= 0.5) & pl.col("lowmargin")))
    npairs = srt.join(z.select("qi"), on="qi").filter(pl.col("k") <= 3).height
    print(f"zone [{lo},{hi}) + lowmargin: records {z.height:,} of {top.height:,}; top-3 pairs {npairs:,}; errors in zone:",
          dict(z.group_by("out").len().iter_rows()))
# oracle fixes
def ev(D): r = E.evaluate_D(D); return round(r[("REPORT","mix")],5), round(r[("TUNE","mix")],5)
print("base", ev(D0))
# fix FP_decoy: remove accepted decoy pairs
print("fix FP_decoy", ev(D0.join(Vx.select("qi","di","label","grp"), on=["qi","di"]).filter(~((pl.col("label")==0)&(pl.col("grp")=="D_v")))))
print("fix all FP", ev(D0.join(Vx.select("qi","di","label","grp"), on=["qi","di"]).filter(pl.col("label")==1)))
Tt = Vx.filter(pl.col("label")==1).select("qi","di")
fixrej = top.filter(pl.col("out")=="FN_rejected_top1").select("qi","di")
print("fix FN_rejected_top1", ev(pl.concat([D0.select("qi","di"), fixrej])))
fixout = Tt.join(top.filter(pl.col("out")=="FN_outranked").select("qi"), on="qi")
print("fix FN_outranked", ev(pl.concat([D0.select("qi","di"), fixout])))
print("all cand-oracle", ev(Tt))
top.write_parquet("/home/arush/amlc_ws/agents/r2/f6plus/work/hold_top.parquet")
