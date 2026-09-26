import sys; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, p2
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"
V = pl.read_parquet("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet")
E = p2.Evaluator(V); Vx = E.Vx
D0 = p2.decide_m(Vx, 0.5, 0.3).select("qi", "di")
Y = pl.read_parquet(f"{W}/hold_newp_A.parquet").join(Vx.select("qi", "di", "src", "label", "grp").join(V.select("qi", "di", "country"), on=["qi", "di"]), on=["qi", "di"])
D1 = p2.decide_m(Y, 0.65, 0.4).select("qi", "di")
lab = Vx.select("qi", "di", "label", "grp").join(V.select("qi", "di", "country"), on=["qi", "di"])
add = D1.join(D0, on=["qi", "di"], how="anti").join(lab, on=["qi", "di"]); rem = D0.join(D1, on=["qi", "di"], how="anti").join(lab, on=["qi", "di"])
for nm, d in (("added", add), ("removed", rem)):
    print(nm, d.height, "true", d["label"].sum(), "decoy(D_v)", ((d["label"] == 0) & (d["grp"] == "D_v")).sum(), "wrongS1", ((d["label"] == 0) & (d["grp"] == "HOLD")).sum(),
          dict(d.group_by("country").len().iter_rows()))
print("F6 pairs", D0.height, "combiner pairs", D1.height)
