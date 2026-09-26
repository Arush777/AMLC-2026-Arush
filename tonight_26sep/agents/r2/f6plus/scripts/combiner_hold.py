"""US/IN: F6 x Qwen3.5 combiner on F6 HOLD (P2 eb/IDX). Train on one half's S1 pairs, evaluate on the other (both directions).
Zone records only get a new score; all other records keep F6 p. Evaluated S1 = HOLD minus S1s seen by the LLM in training."""
import sys, glob, json; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, numpy as np, lightgbm as lgb, p2
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"
V = pl.read_parquet("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet")
LLMTR = pl.read_parquet("/home/arush/amlc_ws/hf/hub/datasets--Arushhh--amlc-work/snapshots/266d3fe5981ccddabc980bb6f5048cb24493477f/ce/train_pairs.parquet").filter(pl.col("split") == "train").head(500000)
s1m = pl.read_parquet(f"{W}/s1train_map.parquet"); pm = pl.read_parquet(f"{W}/pool_map.parquet")
bad_di = s1m.join(LLMTR.select(pl.col("s1_id").alias("entity_id")).unique(), on="entity_id", how="semi").select("di")
scored = p2._HOLD.join(bad_di, on="di", how="anti")
print("scored S1", scored.height, "of", p2._HOLD.height)
E = p2.Evaluator(V, scored=scored); Vx = E.Vx
XF = pl.read_parquet(f"{W}/hold_V_ce.parquet")   # full (pre-IDX) lists: CE + Qwen per-record features computed here (as F6 did for CE feats)
Q = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f"{W}/hold_llm_pr/part_*.parquet"))])
XF = XF.join(Q, on=["qi", "di"], how="left").with_columns(pl.when(pl.col("ce2_rank") <= 3).then(pl.col("llm_logit")).otherwise(None).alias("llm_logit"))
XF = XF.with_columns(pl.col("llm_logit").rank("ordinal", descending=True).over("qi").alias("qrk"),
                     (pl.col("llm_logit").max().over("qi") - pl.col("llm_logit")).alias("qgap"),
                     (pl.col("llm_logit").exp() / (pl.col("llm_logit").exp().sum().over("qi") + 1.0)).alias("qpnull"))
X = XF.join(Vx.select("qi", "di"), on=["qi", "di"])   # IDX rows
# zone = proxy zone computable on test (top-1 ce2_pnull in [0.001, 0.999) or low ce2 margin); Qwen pairs = top-3 by ce2 (as on test)
_t1 = XF.filter(pl.col("ce2_rank") == 1).select("qi", pl.col("ce2_pnull").alias("pn1"))
_t2 = XF.filter(pl.col("ce2_rank") == 2).select("qi", pl.col("ce2_pnull").alias("pn2"))
_T = _t1.join(_t2, on="qi", how="left").with_columns(pl.col("pn2").fill_null(0.0))
zone = _T.filter(((pl.col("pn1") >= 0.001) & (pl.col("pn1") < 0.999)) | ((pl.col("pn1") >= 0.3) & (pl.col("pn1") - pl.col("pn2") < 0.5))).select("qi")
print("proxy zone records", zone.height, flush=True)
X = X.join(zone.with_columns(pl.lit(1).alias("inzone")), on="qi", how="left").with_columns(pl.col("inzone").fill_null(0))
lg = lambda c: (pl.col(c).clip(1e-6, 1 - 1e-6) / (1 - pl.col(c).clip(1e-6, 1 - 1e-6))).log()
X = X.with_columns(lg("p").alias("lp"),
                   pl.col("p").max().over("qi").alias("pmax"),
                   pl.col("p").rank("ordinal", descending=True).over("qi").alias("prk"),
                   pl.len().over("qi").alias("ncand"))
X = X.with_columns((pl.col("pmax") - pl.col("p")).alias("pgap"),
                   pl.col("p").sort(descending=True).over("qi").alias("_ps"))
p2nd = X.filter(pl.col("prk") == 2).select("qi", pl.col("p").alias("p2nd"))
X = X.join(p2nd, on="qi", how="left").with_columns(pl.col("p2nd").fill_null(0.0)).drop("_ps")

# half by S1 of the pair
X = X.join(p2._S1.select("di", "half"), on="di", how="left")
FEATS_A = ["lp", "prk", "pgap", "p2nd", "ncand", "src", "llm_logit", "qrk", "qgap", "qpnull", "ce2", "ce2_rank", "ce2_gap", "ce2_pnull", "ce3", "ce3_pnull", "ce4", "ce4_pnull"]
FEATS_B = [f for f in FEATS_A if f not in ("lp", "prk", "pgap", "p2nd")] + ["f6acc"]
FEATS_A0 = [f for f in FEATS_A if f not in ("llm_logit", "qrk", "qgap", "qpnull")]   # control: same model without LLM
# F6 accepted flag (rule 0.5/0.3 on p) for variant B
D0 = p2.decide_m(Vx, 0.5, 0.3).select("qi", "di", pl.lit(1).alias("f6acc"))
X = X.join(D0, on=["qi", "di"], how="left").with_columns(pl.col("f6acc").fill_null(0))
Z = X.filter(pl.col("inzone") == 1)
bad_pairs = LLMTR.select(pl.col("s1_id").alias("entity_id"), pl.col("cand_id").alias("vid")).join(s1m.select("di", "entity_id"), on="entity_id").join(
    pm.select("qi", pl.col("entity_id").alias("vid")), on="vid").select("qi", "di")
Z = Z.join(bad_pairs, on=["qi", "di"], how="anti").join(bad_di, on="di", how="anti")
print("zone pairs", Z.height, "records", Z["qi"].n_unique(), "pos", Z["label"].sum())
import os
LR_, NL_, ROUNDS_ = float(os.environ.get("LR", 0.05)), int(os.environ.get("NL", 31)), int(os.environ.get("ROUNDS", 400))
params = dict(objective="binary", learning_rate=LR_, num_leaves=NL_, min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, num_threads=16, seed=42, verbose=-1, deterministic=True)
def fit_pred(feats, tr, te, rounds=None):
    rounds = rounds or ROUNDS_
    b = lgb.train(params, lgb.Dataset(tr.select(feats).to_numpy(), tr["label"].to_numpy(), feature_name=feats), rounds)
    return b.predict(te.select(feats).to_numpy()), b
def newV(pz):   # pz: qi, di, pnew for zone pairs (all zone pairs of all halves); others keep p
    Y = Vx.join(pz, on=["qi", "di"], how="left")
    return Y.with_columns(pl.when(pl.col("qi").is_in(zone["qi"].implode())).then(pl.col("pnew").fill_null(0.0)).otherwise(pl.col("p")).alias("p")).drop("pnew")
res = {}
grid = [(t, m) for t in (0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7) for m in (0.0, 0.1, 0.2, 0.3, 0.4)]
base = E.evaluate_D(p2.decide_m(Vx, 0.5, 0.3))
print("F6 base (0.5,0.3): TUNE %.5f REPORT %.5f | US %.5f/%.5f IN %.5f/%.5f" % (base[("TUNE","mix")], base[("REPORT","mix")], base[("TUNE","US")], base[("REPORT","US")], base[("TUNE","India")], base[("REPORT","India")]), flush=True)
ZA = Z.filter(pl.col("llm_logit").is_not_null())
TE = X.filter((pl.col("inzone") == 1) & pl.col("llm_logit").is_not_null())
ARMS = {"A_p+llm": FEATS_A, "A0_p_nollm": FEATS_A0, "B_ce+llm+f6acc": FEATS_B, "A2_p+llm+f6acc": FEATS_A + ["f6acc"]}
for name in os.environ.get("ARMS", "A_p+llm,A0_p_nollm,B_ce+llm+f6acc").split(","):
    feats = ARMS[name]
    parts = []
    for trh, teh in (("TUNE", "REPORT"), ("REPORT", "TUNE")):
        pr, b = fit_pred(feats, ZA.filter(pl.col("half") == trh), TE.filter(pl.col("half") == teh))
        parts.append(TE.filter(pl.col("half") == teh).select("qi", "di").with_columns(pl.Series("pnew", pr)))
        if trh == "TUNE":
            imp = sorted(zip(feats, b.feature_importance("gain")), key=lambda x: -x[1]); tot = sum(v for _, v in imp)
            print(name, "gain", [(k, round(v / tot * 100, 1)) for k, v in imp[:8]], flush=True)
    Y = newV(pl.concat(parts))
    rows = []
    for t, m in grid:
        r = E.evaluate_D(p2.decide_m(Y, t, m)); rows.append((t, m, r[("TUNE", "mix")], r[("REPORT", "mix")], r[("REPORT", "US")], r[("REPORT", "India")]))
    rows.sort(key=lambda x: -x[2])
    tb = rows[0]; at = [x for x in rows if x[0] == 0.5 and x[1] == 0.3][0]
    print(f"{name}: TUNE-best rule {tb[:2]} TUNE {tb[2]:.5f} REPORT {tb[3]:.5f} (US {tb[4]:.5f} IN {tb[5]:.5f}) | at (0.5,0.3) TUNE {at[2]:.5f} REPORT {at[3]:.5f} | F6 REPORT {base[('REPORT','mix')]:.5f} -> delta {tb[3]-base[('REPORT','mix')]:+.5f}", flush=True)
    res[name] = {"tune_best": tb, "at_base": at, "top5": rows[:5]}
    Y.select("qi", "di", "p").write_parquet(f"{W}/hold_newp_{name.split('_')[0]}{os.environ.get('TAG', '')}.parquet")
json.dump({k: str(v) for k, v in res.items()}, open(f"{W}/combiner_hold_res{os.environ.get('TAG', '')}.json", "w"), indent=1)
