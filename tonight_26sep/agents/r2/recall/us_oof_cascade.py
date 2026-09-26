# Re-verify our route's cascade on US OOF (Q_India run, folds != -1): decode the final calibrated p on ALL candidates vs on
# the stage-1 survivors only (= rows the LLM scored, i.e. stage-1 cal > 1e-3), one parent per vendor; macro F0.5 with labels.
import sys, numpy as np, polars as pl
sys.path.insert(0, "/home/arush/amlc_ws/agents/ideas/judges_scratch")
from harness import decode
from base import *
Q = pl.read_parquet(f"{W}/box/exp26/q35/Q_India/oof.parquet", columns=["s1_id", "cand_id", "label", "cal", "fold"])
L = pl.read_parquet(f"{W}/box/exp26/q35/cands_q35_US2India_scores.parquet").select("s1_id", "cand_id", llm=pl.lit(True))
Q = Q.join(L, on=["s1_id", "cand_id"], how="left").with_columns(pl.col("llm").fill_null(False))
g = pl.read_parquet(f"{W}/f2/data/pairs.parquet").rename({"a": "s1_id", "b": "cand_id"})
def run(d, S1):
    codes = d["s1_id"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64); u, codes = np.unique(codes, return_inverse=True)
    p = d["cal"].to_numpy().astype(np.float64); sel, _ = decode(codes, p, n_jobs=8)
    idx = np.flatnonzero(sel); cc = d["cand_id"].cast(pl.Categorical).to_physical().to_numpy()
    o = np.lexsort((-p[idx], cc[idx])); sidx = idx[o]; c2 = cc[sidx]; first = np.ones(len(sidx), bool); first[1:] = c2[1:] != c2[:-1]
    sel = np.zeros(len(sel), bool); sel[sidx[first]] = True
    s = d.filter(pl.Series(sel)).select("s1_id", "cand_id")
    gt = g.join(S1, on="s1_id", how="semi")
    t = s.join(gt.with_columns(y=pl.lit(1)), on=["s1_id", "cand_id"], how="left").with_columns(pl.col("y").fill_null(0))
    per = S1.join(t.group_by("s1_id").agg(k=pl.len(), tp=pl.col("y").sum()), on="s1_id", how="left").join(gt.group_by("s1_id").agg(nt=pl.len()), on="s1_id", how="left").fill_null(0)
    f = pl.when(pl.col("nt") == 0).then((pl.col("k") == 0).cast(pl.Float64)).when(pl.col("k") == 0).then(0.0).otherwise(5 * pl.col("tp") / (4 * pl.col("k") + pl.col("nt")))
    return per.with_columns(f=f)["f"].mean(), s
for name, filt in [("US OOF", pl.col("fold") != -1), ("India rehearsal", pl.col("fold") == -1)]:
    d = Q.filter(filt); S1 = d.select("s1_id").unique()
    f_all, s_all = run(d, S1); f_sv, s_sv = run(d.filter("llm"), S1)
    print(f"{name}: S1 {S1.height:,}; cands/S1 all {d.height / S1.height:.2f} -> survivors {d.filter('llm').height / S1.height:.2f}; "
          f"F0.5 all {f_all:.5f} vs survivors-only {f_sv:.5f} ({f_sv - f_all:+.6f}); selections identical: {s_all.join(s_sv, on=['s1_id','cand_id'], how='anti').height == 0 and s_sv.join(s_all, on=['s1_id','cand_id'], how='anti').height == 0}", flush=True)
