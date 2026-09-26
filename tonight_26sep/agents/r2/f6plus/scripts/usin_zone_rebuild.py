"""Rebuild F6 v1 features for US/IN test zone records (all their F6 candidate pairs) and compute F6's exact p with
lgbm_us_india_f_bg_spec. usage: usin_zone_rebuild.py <zone_qi.parquet> <out.parquet>
Steps: e5-small-ft cosines (GPU) -> BM25 name/addr top-20 vs all S1 of the country -> v1 features.py code -> CE feats -> LGBM."""
import sys, json, time, numpy as np, polars as pl
ZP, OUT, MODE = sys.argv[1], sys.argv[2], sys.argv[3]
if MODE == 'enc': import torch
from multiprocessing import Pool
sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts")
sys.path.insert(0, "/home/arush/amlc_ws/amlc-scored/v2_F6_0.98725/f6code/team_submission/code/business_entity_resolution/src/v1")
if MODE == "feat":
    import fr_features as FF
    from sparse import retrieve
    from rapidfuzz import fuzz
    from rapidfuzz.process import cpdist
    import lightgbm as lgb
else:
    from transformers import AutoTokenizer, AutoModel
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; MP = "/home/arush/amlc_ws/f6/models/retriever_e5-small_finetuned"; T0 = time.time()
if MODE == "feat": FF.SMAP.update(json.load(open(f"{W}/state_map.json")))
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
zone = pl.read_parquet(ZP).select(pl.col("qi").cast(pl.Int32)).unique()
X = pl.read_parquet(f"{W}/test_ce_all.parquet").join(zone, on="qi", how="semi")
log("zone records", zone.height, "pairs", X.height)
q = pl.read_parquet(f"{W}/usin_q.parquet").join(zone, on="qi", how="semi")
dall = pl.read_parquet(f"{W}/usin_s1.parquet")
dz = dall.join(X.select("di").unique(), on="di", how="semi")
if MODE == "enc":
    # ---- e5-small-ft embeddings (sentence-transformers equivalent: mean pooling, L2, max_seq_length 64, fp16)
    dev = "cuda"; tok = AutoTokenizer.from_pretrained(MP); model = AutoModel.from_pretrained(MP, dtype=torch.float16).to(dev).eval()
    @torch.no_grad()
    def encode(texts, bs=1024):
        order = np.argsort([len(t) for t in texts]); out = np.empty((len(texts), 384), np.float32)
        for i in range(0, len(texts), bs):
            ix = order[i:i + bs]
            f = tok([texts[j] for j in ix], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            h = model(**f).last_hidden_state; m = f["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = torch.nn.functional.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).float(), p=2, dim=1)
            out[ix] = e.cpu().numpy().astype(np.float16).astype(np.float32)
        return out
    qpos = {v: i for i, v in enumerate(q["qi"].to_list())}; dpos = {v: i for i, v in enumerate(dz["di"].to_list())}
    qi_ix = np.array([qpos[v] for v in X["qi"].to_list()]); di_ix = np.array([dpos[v] for v in X["di"].to_list()])
    cos = {}
    for f, nm in (("text_full", "cos_f"), ("text_name", "cos_n"), ("text_addr", "cos_a")):
        A = encode(q[f].to_list()); B = encode(dz[f].to_list())
        cos[nm] = (A[qi_ix] * B[di_ix]).sum(1); log("encoded", f)
    del model; torch.cuda.empty_cache()
    P = X.select("qi", "di").with_columns([pl.Series(k, v.astype(np.float32)) for k, v in cos.items()])
    P.write_parquet(OUT + ".cos.parquet"); log("cos written"); sys.exit(0)
P = X.select("qi", "di").join(pl.read_parquet(OUT + ".cos.parquet"), on=["qi", "di"], how="left")
P = P.with_columns(pl.col("cos_f").rank("ordinal", descending=True).over("qi").cast(pl.Int16).alias("r_df"))
# ---- BM25 (queries = zone records; docs = all S1 of the country)
strip = lambda s: s.str.replace(r"^(query|passage): ", "")
Bs = []
for c in ("US", "India"):
    qc, dc = q.filter(pl.col("country") == c), dall.filter(pl.col("country") == c); dids = dc["di"].cast(pl.Int64).to_numpy()
    for ch, field in (("bn", "text_name"), ("ba", "text_addr")):
        idx, sc, st = retrieve(strip(qc[field]).to_list(), strip(dc[field]).to_list(), "bm25", 20, procs=16)
        idx = np.where(idx >= 0, dids[np.maximum(idx, 0)], -1); n, k = idx.shape
        Bs.append((ch, pl.DataFrame({"qi": np.repeat(qc["qi"].to_numpy(), k).astype(np.int32), "di": idx.ravel().astype(np.int32),
                   f"r_{ch}": np.tile(np.arange(1, k + 1, dtype=np.int16), n), f"s_{ch}": sc.astype(np.float16).astype(np.float32).ravel()}).filter(pl.col("di") >= 0)))
        log("bm25", c, ch, st)
for ch in ("bn", "ba"):
    B = pl.concat([b for c, b in Bs if c == ch])
    P = P.join(B, on=["qi", "di"], how="left").with_columns(pl.col(f"r_{ch}").fill_null(0), pl.col(f"s_{ch}").fill_null(0))
P = P.sort(["qi", "r_df"])
d = dall.with_columns(pl.len().over(["country", "name_latin"]).alias("pop_name"), pl.len().over(["country", "addr_clean"]).alias("pop_addr"))
P = P.with_columns(
    pl.col("cos_f").rank("ordinal", descending=True).over("qi").alias("rank_f"), pl.col("cos_n").rank("ordinal", descending=True).over("qi").alias("rank_n"),
    pl.col("cos_a").rank("ordinal", descending=True).over("qi").alias("rank_a"), (pl.col("cos_f").max().over("qi") - pl.col("cos_f")).alias("gap_f"),
    (pl.col("cos_n").max().over("qi") - pl.col("cos_n")).alias("gap_n"), (pl.col("cos_a").max().over("qi") - pl.col("cos_a")).alias("gap_a"),
    (pl.col("cos_f").max().over("qi") - pl.col("cos_f").top_k(2).min().over("qi")).alias("gap12_f"), pl.len().over("qi").alias("n_cand"))
P = P.join(q.select("qi", "src", "country", pl.col("name_latin").alias("qn"), pl.col("addr_clean").alias("qa"), pl.col("nums").alias("qnum"),
                    "is_alias", "is_domain", "is_indic", "addr_null"), on="qi", how="left")
P = P.join(d.select("di", pl.col("name_latin").alias("dn"), pl.col("addr_clean").alias("da"), pl.col("nums").alias("dnum"), "pop_name", "pop_addr"), on="di", how="left")
qn, dn = P["qn"].to_list(), P["dn"].to_list(); qa, da = P["qa"].to_list(), P["da"].to_list(); wk = 16
feats = {"n_tset": cpdist(qn, dn, scorer=fuzz.token_set_ratio, workers=wk), "n_tsort": cpdist(qn, dn, scorer=fuzz.token_sort_ratio, workers=wk),
         "n_partial": cpdist(qn, dn, scorer=fuzz.partial_ratio, workers=wk), "n_ratio": cpdist(qn, dn, scorer=fuzz.ratio, workers=wk),
         "n_nospace": cpdist([x.replace(" ", "") for x in qn], [x.replace(" ", "") for x in dn], scorer=fuzz.ratio, workers=wk),
         "n_core_tset": cpdist([FF.core(x) for x in qn], [FF.core(x) for x in dn], scorer=fuzz.token_set_ratio, workers=wk),
         "n_leet_tsort": cpdist([FF.leet(x) for x in qn], dn, scorer=fuzz.token_sort_ratio, workers=wk),
         "a_tset": cpdist(qa, da, scorer=fuzz.token_set_ratio, workers=wk), "a_ratio": cpdist(qa, da, scorer=fuzz.token_sort_ratio, workers=wk)}
qnum, dnum = P["qnum"].to_list(), P["dnum"].to_list(); ctry = P["country"].to_list(); CH = 100_000
with Pool(16) as pool:
    py = np.concatenate(pool.map(FF._py_feats, [(qa[i:i + CH], da[i:i + CH], qnum[i:i + CH], dnum[i:i + CH], ctry[i:i + CH]) for i in range(0, len(qa), CH)]))
names = ["a_contain", "num_main_in", "num_main_eq", "num_any", "num_prefix", "state_match", "d_ncomp", "num_missing", "num_missing_frac"]
P = P.with_columns([pl.Series(k, v.astype(np.float32)) for k, v in feats.items()] + [pl.Series(n, py[:, j]) for j, n in enumerate(names)] + [
    (pl.col("is_alias").cast(pl.Boolean) & (pl.col("qn") == pl.col("dn"))).cast(pl.Int8).alias("alias_eq"),
    (pl.col("is_domain").cast(pl.Boolean) & (pl.col("qn").str.replace_all(" ", "") == pl.col("dn").str.replace_all(" ", ""))).cast(pl.Int8).alias("domain_eq"),
    (pl.col("qnum") == "").cast(pl.Int8).alias("q_no_nums"), pl.col("qn").str.len_chars().alias("len_qn"), pl.col("dn").str.len_chars().alias("len_dn"),
    pl.col("qa").str.len_chars().alias("len_qa"), pl.col("da").str.len_chars().alias("len_da")]).drop("qn", "dn", "qa", "da", "qnum", "dnum")
log("features", P.shape)
CE = X.select("qi", "di", *[f"{n}{s}" for n in ("ce", "ce2", "ce3", "ce4") for s in ("", "_rank", "_gap", "_pnull")], "f6acc")
P = P.join(CE, on=["qi", "di"], how="left")
S = json.load(open("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/summary.json"))
bst = lgb.Booster(model_file="/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/lgbm.txt")
P = P.with_columns(pl.Series("p", bst.predict(P.select(S["feats"]).to_numpy(), num_iteration=S["iters"], num_threads=16)))
P.write_parquet(OUT)
D = FF_decide = None
sys.path.insert(0, "/home/arush/amlc_ws/agents/r2/f6plus/scripts"); import p2
D = p2.decide_m(P.select("qi", "di", "src", "p"), 0.5, 0.3).select("qi", "di", pl.lit(1).alias("acc"))
J = P.select("qi", "di", "f6acc").join(D, on=["qi", "di"], how="left").with_columns(pl.col("acc").fill_null(0))
log("reproduction of F6 decisions on zone pairs: agree", (J["acc"] == J["f6acc"]).mean(), "F6 acc", J["f6acc"].sum(), "ours", J["acc"].sum(),
    "both", ((J["acc"] == 1) & (J["f6acc"] == 1)).sum())
log("done")
