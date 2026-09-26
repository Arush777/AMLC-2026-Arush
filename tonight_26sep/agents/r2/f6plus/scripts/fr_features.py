"""F6 France rebuild step 4 (CPU): cands.py join (BM25 ranks/scores) + features.py (verbatim feature code) for France pairs.
Output work/fr/feat.parquet with qi, di (global) + F6's v1 feature columns."""
import sys, os, re, json, time, numpy as np, polars as pl
from multiprocessing import Pool
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist
W = "/home/arush/amlc_ws/agents/r2/f6plus/work/fr"; T0 = time.time()
SMAP = {}   # state_map is fitted on US/India train only: no 'France|...' keys -> state_match = -1 for every France pair (as in F6)
CORE_DROP = set("""inc incorporated llc l.l.c ltd limited pvt private corp corporation co company pc p.c pllc lp llp plc
sas sarl sa sci sasu eurl s.a.s s.a s.a.r.l ets services service center centre partners group groupe holdings holding
the and & of france india usa international enterprises""".split())
LEET = str.maketrans("013457", "oleast"); _MIX = re.compile(r"(?=\S*\d)(?=\S*[a-z])\S+")
def core(s): return " ".join(t for t in s.split() if t.strip(".,") not in CORE_DROP)
def leet(s): return _MIX.sub(lambda m: m.group(0).translate(LEET), s)
def _py_feats(args):
    qa, da, qn, dn, ctry = args
    out = np.zeros((len(qa), 9), np.float32)
    for i in range(len(qa)):
        a, b = qa[i], da[i]
        qt, dt = set(a.replace(",", " ").split()), set(b.replace(",", " ").split())
        out[i, 0] = len(qt & dt) / len(qt) if qt else -1
        x, y = qn[i].split(), dn[i].split()
        if x and y:
            m1 = x[0] if x else ""
            out[i, 1] = -1 if not x else float(m1 in y); out[i, 2] = float(x[0] == y[0]); out[i, 3] = float(bool(set(x) & set(y)))
            out[i, 4] = float(any((u != v) and (u.startswith(v) or v.startswith(u) or u.endswith(v) or v.endswith(u)) for u in x[:2] for v in y[:2]))
        else:
            out[i, 1:5] = -1
        dc = set(c.strip() for c in b.split(","))
        known = [SMAP[k] for k in (f"{ctry[i]}|{c.strip()}" for c in a.split(",")) if k in SMAP] if a else []
        out[i, 5] = -1 if not known else sum(v in dc for v in known) / len(known)
        out[i, 6] = len(dc)
        xs, ys = set(x), set(y)
        out[i, 7] = len(xs - ys) if xs else -1
        out[i, 8] = len(xs - ys) / len(xs) if xs else -1
    return out
if __name__ == "__main__":
    P = pl.read_parquet(f"{W}/dense_pairs.parquet").select(pl.col("qi").cast(pl.Int32), pl.col("di").cast(pl.Int32), "r_df", "cos_f", "cos_n", "cos_a")
    for ch in ("bn", "ba"):
        b = np.load(f"{W}/bm25_{'name' if ch == 'bn' else 'addr'}.npz"); n, k = b["idx"].shape
        B = pl.DataFrame({"qi": np.repeat(b["qi"], k).astype(np.int32), "di": b["idx"].ravel().astype(np.int32),
                          f"r_{ch}": np.tile(np.arange(1, k + 1, dtype=np.int16), n), f"s_{ch}": b["score"].ravel().astype(np.float32)}).filter(pl.col("di") >= 0)
        P = P.join(B, on=["qi", "di"], how="left").with_columns(pl.col(f"r_{ch}").fill_null(0), pl.col(f"s_{ch}").fill_null(0))
    P = P.sort(["qi", "r_df"])
    q = pl.read_parquet(f"{W}/q.parquet").with_columns(pl.col("qi").cast(pl.Int32)); d = pl.read_parquet(f"{W}/s1.parquet").with_columns(pl.col("di").cast(pl.Int32))
    d = d.with_columns(pl.len().over(["country", "name_latin"]).alias("pop_name"), pl.len().over(["country", "addr_clean"]).alias("pop_addr"))
    P = P.with_columns(
        pl.col("cos_f").rank("ordinal", descending=True).over("qi").alias("rank_f"), pl.col("cos_n").rank("ordinal", descending=True).over("qi").alias("rank_n"),
        pl.col("cos_a").rank("ordinal", descending=True).over("qi").alias("rank_a"), (pl.col("cos_f").max().over("qi") - pl.col("cos_f")).alias("gap_f"),
        (pl.col("cos_n").max().over("qi") - pl.col("cos_n")).alias("gap_n"), (pl.col("cos_a").max().over("qi") - pl.col("cos_a")).alias("gap_a"),
        (pl.col("cos_f").max().over("qi") - pl.col("cos_f").top_k(2).min().over("qi")).alias("gap12_f"), pl.len().over("qi").alias("n_cand"))
    P = P.join(q.select("qi", "src", pl.col("name_latin").alias("qn"), pl.col("addr_clean").alias("qa"), pl.col("nums").alias("qnum"),
                        "is_alias", "is_domain", "is_indic", "addr_null"), on="qi", how="left")
    P = P.join(d.select("di", pl.col("name_latin").alias("dn"), pl.col("addr_clean").alias("da"), pl.col("nums").alias("dnum"), "pop_name", "pop_addr"), on="di", how="left")
    qn, dn = P["qn"].to_list(), P["dn"].to_list(); qa, da = P["qa"].to_list(), P["da"].to_list()
    wk = 16
    feats = {"n_tset": cpdist(qn, dn, scorer=fuzz.token_set_ratio, workers=wk), "n_tsort": cpdist(qn, dn, scorer=fuzz.token_sort_ratio, workers=wk),
             "n_partial": cpdist(qn, dn, scorer=fuzz.partial_ratio, workers=wk), "n_ratio": cpdist(qn, dn, scorer=fuzz.ratio, workers=wk),
             "n_nospace": cpdist([x.replace(" ", "") for x in qn], [x.replace(" ", "") for x in dn], scorer=fuzz.ratio, workers=wk),
             "n_core_tset": cpdist([core(x) for x in qn], [core(x) for x in dn], scorer=fuzz.token_set_ratio, workers=wk),
             "n_leet_tsort": cpdist([leet(x) for x in qn], dn, scorer=fuzz.token_sort_ratio, workers=wk),
             "a_tset": cpdist(qa, da, scorer=fuzz.token_set_ratio, workers=wk), "a_ratio": cpdist(qa, da, scorer=fuzz.token_sort_ratio, workers=wk)}
    qnum, dnum = P["qnum"].to_list(), P["dnum"].to_list(); ctry = ["France"] * len(qa); CH = 100_000
    with Pool(16) as pool:
        py = np.concatenate(pool.map(_py_feats, [(qa[i:i + CH], da[i:i + CH], qnum[i:i + CH], dnum[i:i + CH], ctry[i:i + CH]) for i in range(0, len(qa), CH)]))
    names = ["a_contain", "num_main_in", "num_main_eq", "num_any", "num_prefix", "state_match", "d_ncomp", "num_missing", "num_missing_frac"]
    P = P.with_columns([pl.Series(k, v.astype(np.float32)) for k, v in feats.items()] + [pl.Series(n, py[:, j]) for j, n in enumerate(names)] + [
        (pl.col("is_alias").cast(pl.Boolean) & (pl.col("qn") == pl.col("dn"))).cast(pl.Int8).alias("alias_eq"),
        (pl.col("is_domain").cast(pl.Boolean) & (pl.col("qn").str.replace_all(" ", "") == pl.col("dn").str.replace_all(" ", ""))).cast(pl.Int8).alias("domain_eq"),
        (pl.col("qnum") == "").cast(pl.Int8).alias("q_no_nums"), pl.col("qn").str.len_chars().alias("len_qn"), pl.col("dn").str.len_chars().alias("len_dn"),
        pl.col("qa").str.len_chars().alias("len_qa"), pl.col("da").str.len_chars().alias("len_da")])
    P = P.drop("qn", "dn", "qa", "da", "qnum", "dnum")
    P.write_parquet(f"{W}/feat.parquet"); print("features", P.shape, round(time.time() - T0), flush=True)
