import sys, time; sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
import polars as pl, p2
T0=time.time()
V = pl.read_parquet("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet")
E = p2.Evaluator(V)
print("prep", time.time()-T0, "Vx", E.Vx.height, "w_o", E.w_o)
for t, m in ((0.5, 0.3), (0.65, 0.0), (0.5, 0.0)):
    r = E.evaluate_rule(t, m)
    print(t, m, {f"{k[0]}_{k[1]}": round(v, 5) for k, v in r.items() if k != "perS1"}, round(time.time()-T0,1))
