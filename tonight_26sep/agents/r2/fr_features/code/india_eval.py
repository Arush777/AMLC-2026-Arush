"""India rehearsal, labelled: decode fold -1 rows (exact expected-F0.5 + one parent, harness port of src/decode.py), then per
cell TP/FP of the selection and the label-free meters (mirror excess, unique-name empty-address acceptance) vs truth.
    python india_eval.py NAME=oof.parquet [NAME2=oof2.parquet ...]"""
import sys
import numpy as np, polars as pl
sys.path.insert(0, "/home/arush/amlc_ws/agents/ideas/ensemble_integration_scratch")
import harness
SET = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
D = pl.read_parquet("work/desc_qindia.parquet", columns=["s1_id", "cand_id", "country_1", "dno", "near", "add", "drop", "aempty_2", "core_1", "core_2"])
R = pl.read_parquet("work/roles_qindia.parquet").filter((pl.col("kind") == "add") & (pl.col("country") == "india")).select("t", "score")
S1 = pl.scan_parquet("/home/arush/amlc_ws/gates/noise/R/norm/s1.parquet").select("country", "name_core").filter(pl.col("country").str.to_lowercase() == "india").collect()
m = S1.group_by(pl.col("name_core").fill_null("").alias("core_1")).len().rename({"len": "m"})
rows = []
for spec in sys.argv[1:]:
    name, path = spec.split("=", 1)
    O = pl.read_parquet(path, columns=["s1_id", "cand_id", "label", "cal", "fold"]).filter(pl.col("fold") == -1)
    ev = harness.Evaluator(O, n_jobs=6)
    f, sel, fs, ef = ev.f05(O["cal"].to_numpy())
    st = ev.stats(sel)
    X = O.with_columns(pl.Series("sel", sel)).join(D, on=["s1_id", "cand_id"], how="left").join(m, on="core_1", how="left")
    e = X.select("s1_id", "cand_id", "add").explode("add").rename({"add": "t"}).join(R, on="t", how="left").group_by("s1_id", "cand_id").agg(smax=pl.col("score").max())
    X = X.join(e, on=["s1_id", "cand_id"], how="left")
    a = (pl.when(pl.col("aempty_2")).then(pl.when((pl.col("core_1") == pl.col("core_2")) & (pl.col("m") == 1)).then(pl.lit("A0 uniq-exact")).otherwise(pl.lit("A0 other")))
         .when(pl.col("near") & (pl.col("dno") == 0)).then(pl.when(pl.col("add").list.len() + pl.col("drop").list.len() == 0).then(pl.lit("A1 same tokens")).otherwise(pl.lit("A1 tokens differ")))
         .when(pl.col("near") & pl.col("dno").is_in(SET)).then(pl.lit("A2 +k"))
         .when(pl.col("near") & pl.col("dno").is_in([-k for k in SET])).then(pl.lit("A2 -k"))
         .when(pl.col("near")).then(pl.lit("A2 other")).otherwise(pl.lit("A5 not near")))
    X = X.with_columns(a.alias("a"))
    g = X.group_by("a").agg(pl.len().alias("n"), pl.col("label").sum().alias("true"), (pl.col("sel") & (pl.col("label") == 1)).sum().alias("TP"),
                            (pl.col("sel") & (pl.col("label") == 0)).sum().alias("FP")).sort("a")
    pos = X.filter(pl.col("a") == "A2 +k"); neg = X.filter(pl.col("a") == "A2 -k")
    ua = X.filter(pl.col("a") == "A0 uniq-exact")
    print(f"== {name}: India F0.5 {f:.5f} {st}")
    print(f"   mirror excess sel(+k)-sel(-k) = {int(pos['sel'].sum()) - int(neg['sel'].sum())} ; actual FP at +k = {int((pos['sel'] & (pos['label'] == 0)).sum())}, "
          f"TP at +k = {int((pos['sel'] & (pos['label'] == 1)).sum())}, TP at -k = {int((neg['sel'] & (neg['label'] == 1)).sum())}, FP at -k = {int((neg['sel'] & (neg['label'] == 0)).sum())}")
    print(f"   uniq-name empty-address: n {ua.height}, P(true) {ua['label'].mean():.3f}, accepted {ua['sel'].mean():.3f}, precision of accepted {ua.filter('sel')['label'].mean():.3f}")
    rows.append((name, g))
    pl.Config(tbl_rows=20, tbl_width_chars=200)
    print(g)
