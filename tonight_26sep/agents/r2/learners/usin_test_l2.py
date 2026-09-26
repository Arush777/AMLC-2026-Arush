"""US/IN level-2 TEST probabilities (HF lane stack, variant LALLFR by default), run on the AMLC box with /data/amlc/code.

Mirrors the training-time pipeline of exp26/stack (stack_l1 + stack feats + stack train) for the test table:
  1. features over the dense_ft_ce TEST candidate table (src.features.build_features; competition context = whole table;
     featurised rows = US/IN test S1), exactly as src.predict does (IDF from the test S1 table, AMLC_FREQ_RATE=1);
  2. level 1 = models/dg_ft_ce (mean of the 5 fold models) -> l1 raw; p1 = the level-1 isotonic (iso_l1) stored with the
     level-2 calibrator; noce = stackB_prod/out/l1/model_noce_fold* (mean) -> vendor-side competition over ALL test S1;
  3. level-2 features (src.stack s1_side / coherence on the norm_v2 TEST records / vendor side / f1_ = level-1 features);
  4. level 2 = the saved fold models l2_<VAR>_fold{0..4}.txt (mean) + iso_l2 on gated rows (l1 >= 1e-3); other rows p1.
Outputs in OUT: usin_l2_test_all.parquet (every featurised pair) and usin_l2_test_p.parquet (p >= 0.90), sanity json.
Env: VAR (LALLFR), W (workers, 12), SMOKE (N US/IN S1 ids for a smoke test).
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import polars as pl
import pyarrow as pa

sys.path.insert(0, "/data/amlc/code")
os.environ["AMLC_FREQ_RATE"] = "1"
import lightgbm as lgb  # noqa: E402

from src.decode import decode_arrays  # noqa: E402
from src.features import build_features, build_idf_tables  # noqa: E402
from src.normalize import country_key  # noqa: E402
from src.train_matcher import _as_arrow, load_tables, one_parent, predict_raw, read_cands  # noqa: E402
import src.stack as S  # noqa: E402
from src.stack_l1 import vendor_side  # noqa: E402

T0 = time.time()
W = int(os.environ.get("W", "12"))
VAR = os.environ.get("VAR", "LALLFR")
SMOKE = int(os.environ.get("SMOKE", "0"))
OUT = os.environ.get("OUT", "/data/amlc/exp26/gpuw/r2_learners/usin_test")
DG = "/data/amlc/models/dg_ft_ce"
NOCE = "/data/amlc/exp26/stack/runs/stackB_prod/out/l1"
SHIP = "/data/amlc/exp26/stack/runs/stackE_ship/out/ship"
MODE = os.environ.get("MODE", "test")  # "train": labelled held-out TRAIN S1 check of the same code path


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    tag = (f"_smoke{SMOKE}" if SMOKE else "") + ("_trainchk" if MODE == "train" else "")
    if MODE == "train":
        cands = read_cands("/data/amlc/dense_ft_ce/train_cands_scored.parquet")
        s1_tab, pool_tab = load_tables("/data/amlc/norm_v2", "s1", "s2,s3")
    else:
        cands = read_cands("/data/amlc/dense_ft_ce/test_cands_scored.parquet")
        s1_tab, pool_tab = load_tables("/data/amlc/norm_v2", "t1", "t2,t3")
    idf = build_idf_tables(s1_tab)
    meta = pl.from_arrow(s1_tab.select(["entity_id", "country"])).rename({"entity_id": "s1_id"})
    ckm = {c: country_key(c) for c in meta["country"].fill_null("").unique().to_list()}
    meta = meta.with_columns(pl.col("country").fill_null("").replace_strict(ckm, return_dtype=pl.Utf8).alias("ck"))
    keep = meta.filter(pl.col("ck").is_in(["us", "india"])).get_column("s1_id").cast(pl.Utf8)
    if MODE == "train":
        univ = pl.read_parquet(f"{DG}/oof.parquet", columns=["s1_id"]).unique()
        excl = pl.read_parquet("/data/amlc/ft/out/train_s1_ids.parquet")
        excl = excl.select(pl.col(excl.columns[0]).cast(pl.Utf8).alias("s1_id"))
        pool_ids = pl.DataFrame({"s1_id": keep}).join(univ, on="s1_id", how="anti").join(excl, on="s1_id", how="anti")
        keep = pool_ids.get_column("s1_id").sample(SMOKE or 30000, seed=1)
        log(f"TRAIN check: {pool_ids.height:,} held-out train S1 (not universe, not excluded); sampled {keep.len():,}")
    elif SMOKE:
        keep = keep.sample(SMOKE, seed=0)
    log(f"loaded: cands {cands.height:,}, S1 table {s1_tab.num_rows:,}; US/IN S1 kept {keep.len():,} {ckm}")
    feats = build_features(cands, s1_tab, pool_tab, idf, n_jobs=W, keep_s1=keep)
    del cands, s1_tab, pool_tab, idf
    log(f"features: {len(feats):,} rows")

    dgm = json.load(open(f"{DG}/features.json"))
    dg_b = [lgb.Booster(model_file=f"{DG}/{m}") for m in dgm["models"]]
    l1 = predict_raw(dg_b, feats, dgm["features"], num_threads=W)
    noce_b = [lgb.Booster(model_file=f"{NOCE}/model_noce_fold{k}.txt") for k in range(5)]
    noce_cols = noce_b[0].feature_name()
    assert all(b.feature_name() == noce_cols for b in noce_b)
    nraw = predict_raw(noce_b, feats, noce_cols, num_threads=W)
    vend_src = None
    if MODE == "train":   # vendor side over ALL train S1 needs noce on every train row: stack_l1's l1_all (noce_oof)
        vend_src = pl.read_parquet(f"{NOCE}/l1_all.parquet", columns=["s1_id", "cand_id", "noce_oof"])
    log(f"level 1: mean raw {l1.mean():.4f}; noce mean raw {nraw.mean():.4f}; dg feats {len(dgm['features'])}, "
        f"noce feats {len(noce_cols)}")

    fl = json.load(open(f"{SHIP}/l2_{VAR}_features.json"))
    fcols = fl["features"]
    f1 = [c[3:] for c in fcols if c.startswith("f1_")]
    base = pl.from_arrow(pa.table({"s1_id": _as_arrow(feats["s1_id"]), "cand_id": _as_arrow(feats["cand_id"])}))
    base = base.with_columns(pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8))
    extra = {f"f1_{c}": feats[c].to_numpy().astype(np.float32) for c in f1}
    ctry = feats["country"].astype(str).to_numpy() if "country" in feats.columns else None
    del feats
    cal = pickle.load(open(f"{SHIP}/l2_{VAR}_calibrator.pkl", "rb"))
    iso1, iso2 = cal["iso_l1"], cal["iso_l2"]
    p1 = iso1.predict(l1)
    # every per-row array becomes a column BEFORE any join (alignment by key, never by position)
    df = base.with_columns(pl.Series("l1", l1), pl.Series("p1", p1), pl.Series("noce", nraw.astype(np.float32)),
                           pl.Series("l1_logit", S._logit(l1).astype(np.float32)),
                           pl.col("cand_id").str.starts_with("S2-").cast(pl.Float32).alias("is_s2"),
                           *[pl.Series(k, v) for k, v in extra.items()])
    if ctry is not None:
        df = df.with_columns(pl.Series("ctry", ctry))
    del base, extra
    df = S.s1_side(df, W)          # with_columns only: row order preserved
    log("S1 side done")
    gate = (df.get_column("l1") >= 1e-3).to_numpy()
    G = df.filter(pl.Series(gate))
    slim = df.select("s1_id", "cand_id", "l1", "p1", "noce", *(["ctry"] if ctry is not None else []))
    del df
    ns = argparse.Namespace(norm_dir=("/data/amlc/norm_v2" if MODE == "train" else f"{OUT}/norm_test"),
                            pool_tables="s2,s3", workers=W)
    C = S.coherence(ns, G, np.ones(G.height, dtype=bool))   # rows aligned with G (row index inside)
    G = G.with_columns([pl.Series(f, C[:, j]) for j, f in enumerate(S.COH_FEATURES + S.E_FEATURES)])
    del C
    if vend_src is None:
        v = vendor_side(slim.select("s1_id", "cand_id"), slim.get_column("noce").to_numpy(), gate, None, "all")
    else:
        kk = G.select("s1_id", "cand_id").with_columns(pl.lit(True).alias("_g"))
        vs = vend_src.join(kk, on=["s1_id", "cand_id"], how="left", maintain_order="left")
        in_u = vs.get_column("_g").fill_null(False).to_numpy()
        v = vendor_side(vs.select("s1_id", "cand_id"), vs.get_column("noce_oof").to_numpy(), in_u, None, "all")
        cmp = slim.join(vend_src, on=["s1_id", "cand_id"], how="left", maintain_order="left")
        log(f"noce on-the-fly vs l1_all noce_oof on kept rows: max abs diff "
            f"{(cmp['noce'] - cmp['noce_oof']).abs().max():.2e}, missing {cmp['noce_oof'].null_count():,}")
    n0 = G.height
    G = G.join(v, on=["s1_id", "cand_id"], how="left", maintain_order="left")
    assert G.height == n0
    own, oth = pl.col("vs_all_own"), pl.col("vs_all_sum_other")
    G = G.with_columns((own / (own + oth + 1e-6)).cast(pl.Float32).alias("vs_all_share"))
    log(f"vendor side done; gated rows {n0:,}; level-2 features {len(fcols)}; missing: {[c for c in fcols if c not in G.columns]}; "
        f"null vendor rows {G['vs_all_own'].null_count():,}")
    X = G.select(fcols).to_numpy().astype(np.float32)
    bs = [lgb.Booster(model_file=f"{SHIP}/l2_{VAR}_fold{k}.txt") for k in range(5)]
    assert all(b.feature_name() == fcols for b in bs), "level-2 feature order mismatch"
    r2 = np.mean([b.predict(X, num_threads=W) for b in bs], axis=0)
    G = G.select("s1_id", "cand_id").with_columns(pl.Series("p_l2", iso2.predict(r2).astype(np.float64)))
    del X
    out = slim.join(G, on=["s1_id", "cand_id"], how="left", maintain_order="left")
    assert out.height == slim.height
    out = out.with_columns(pl.coalesce("p_l2", "p1").alias("p"))
    p1 = out.get_column("p1").to_numpy()
    final = out.get_column("p").to_numpy()
    ctry = out.get_column("ctry").to_numpy() if "ctry" in out.columns else None
    log(f"level 2: {n0:,} gated rows scored; mean p1 {p1.mean():.4f} mean final {final.mean():.4f}")
    s1c = out.get_column("s1_id").cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    vc = out.get_column("cand_id").cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    san = {"rows": int(out.height), "gated": int(n0), "var": VAR, "mode": MODE}
    sels = {}
    for lab, p in (("L1", p1), ("L2", final)):
        r = decode_arrays(s1c, p, method="expected_f", n_jobs=W)
        sel = one_parent(r.selected, vc, p)
        sels[lab] = sel
        u = np.unique(s1c)
        per = np.bincount(s1c, weights=sel.astype(float))
        san[lab] = {"pairs": int(sel.sum()), "per_s1": round(float(sel.sum()) / len(u), 4),
                    "empty_share_of_s1_with_cands": round(float((per[u] == 0).mean()), 4),
                    "n_p_ge_098": int((p >= 0.98).sum()), "n_p_ge_095": int((p >= 0.95).sum())}
        if ctry is not None:
            for c in np.unique(ctry):
                san[lab][f"pairs_{c}"] = int(sel[ctry == c].sum())
        log(f"{lab}: {san[lab]}")
    df = out.select("s1_id", "cand_id")
    if MODE == "train":
        sys.path.insert(0, "/data/amlc/exp26/gpuw/r2_learners/usin_test")
        import harness
        harness.GT = "/data/amlc/parquet/gt.parquet"
        pairs = pl.read_parquet("/data/amlc/parquet/pairs.parquet")
        pairs = pairs.rename({pairs.columns[0]: "s1_id", pairs.columns[1]: "cand_id"}).select(
            pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8)).with_columns(pl.lit(1, pl.Int8).alias("label"))
        lab = df.select("s1_id", "cand_id").join(pairs, on=["s1_id", "cand_id"], how="left", maintain_order="left").with_columns(
            pl.col("label").fill_null(0))
        ev = harness.Evaluator(lab, n_jobs=W)
        for labn, p in (("L1", p1), ("L2", final)):
            f, sel, _, _ = ev.f05(p)
            san[labn]["labelled_f05"] = round(f, 5)
            san[labn]["labelled_stats"] = ev.stats(sel)
            log(f"TRAIN-mode labelled check {labn}: macro F0.5 {f:.5f} {ev.stats(sel)}")
    both = sels["L1"] & sels["L2"]
    san["agree"] = {"both": int(both.sum()), "L1_only": int((sels["L1"] & ~sels["L2"]).sum()),
                    "L2_only": int((sels["L2"] & ~sels["L1"]).sum())}
    log(f"selection agreement: {san['agree']}")
    out = out.select("s1_id", "cand_id", pl.col("p").cast(pl.Float32), pl.col("p1").cast(pl.Float32).alias("l1_cal"),
                     pl.col("l1").cast(pl.Float32).alias("l1_raw"), pl.col("noce").alias("noce_raw"),
                     *([pl.col("ctry").alias("country")] if "ctry" in out.columns else [])).with_columns(
        pl.Series("sel_l2", sels["L2"]), pl.Series("sel_l1", sels["L1"]))
    out.write_parquet(f"{OUT}/usin_l2_test_all{tag}.parquet")
    out.filter(pl.col("p") >= 0.90).write_parquet(f"{OUT}/usin_l2_test_p{tag}.parquet")
    json.dump(san, open(f"{OUT}/sanity{tag}.json", "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
