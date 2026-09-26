"""Port of F6 v1 build_norm.py table fitting (translit.json, state_map.json) on ENC+MT train pairs (split reconstructed), plus
v1-normalised US/IN test S1 and test vendor tables (name_latin etc.) for the zone feature rebuild."""
import sys, json, time, polars as pl
from collections import Counter, defaultdict
from multiprocessing import Pool
F6 = "/home/arush/amlc_ws/amlc-scored/v2_F6_0.98725/f6code/team_submission/code/business_entity_resolution/src"
sys.path.insert(0, f"{F6}/v1")
from norm import norm_name, norm_addr, to_latin
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; RAW = "/home/arush/amlc_ws/raw/dataset"; T0 = time.time()
def rd(p):
    df = pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False)
    return df.with_columns([pl.when(pl.col(c) == "").then(None).otherwise(pl.col(c)).alias(c) for c in df.columns])
def _work(args):
    out = []
    for n, a in zip(*args):
        nc, al, dm, ind = norm_name(n); ac, nums, an = norm_addr(a)
        out.append((nc, ac, nums, al, dm, ind, an))
    return out
def normalise(df, pool):
    names, addrs = df["business_name"].to_list(), df["business_address"].to_list(); CH = 20000
    rows = [r for part in pool.imap(_work, [(names[i:i + CH], addrs[i:i + CH]) for i in range(0, len(names), CH)]) for r in part]
    c = list(zip(*rows))
    return df.select("entity_id", "country").with_columns(pl.Series("name_clean", c[0], pl.Utf8), pl.Series("addr_clean", c[1], pl.Utf8),
        pl.Series("nums", c[2], pl.Utf8), pl.Series("is_alias", c[3], pl.Int8), pl.Series("is_domain", c[4], pl.Int8),
        pl.Series("is_indic", c[5], pl.Int8), pl.Series("addr_null", c[6], pl.Int8))
s1m = pl.read_parquet(f"{W}/s1train_map.parquet")
gt = rd(f"{RAW}/train/train_ground_truth.tsv")
pairs = gt.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").str.split(",").alias("m")).explode("m").filter(pl.col("m").is_not_null() & (pl.col("m") != ""))
pairs = pairs.join(s1m.select(pl.col("entity_id").alias("s1"), "split"), on="s1", maintain_order="left")
fitp = pairs.filter(pl.col("split") != "HOLD")
s1raw = rd(f"{RAW}/train/train_source1.tsv"); v23 = pl.concat([rd(f"{RAW}/train/train_source{i}.tsv") for i in (2, 3)])
with Pool(16) as pool:
    ns1 = normalise(s1raw.join(fitp.select(pl.col("s1").alias("entity_id")).unique(), on="entity_id", how="semi", maintain_order="left"), pool)
    nv = normalise(v23.join(fitp.select(pl.col("m").alias("entity_id")), on="entity_id", how="semi", maintain_order="left"), pool)
    print("normalised train fit sets", ns1.height, nv.height, round(time.time() - T0), flush=True)
    P = fitp.join(ns1.select(pl.col("entity_id").alias("s1"), pl.col("name_clean").alias("n1"), pl.col("addr_clean").alias("a1")), on="s1", maintain_order="left").join(
        nv.select(pl.col("entity_id").alias("m"), pl.col("name_clean").alias("nm"), pl.col("addr_clean").alias("am"), "is_indic", "country"), on="m", maintain_order="left")
    cnt = defaultdict(Counter)
    for nm, n1 in P.filter(pl.col("is_indic") == 1).select("nm", "n1").iter_rows():
        a, b = nm.split(" "), n1.split(" ")
        if len(a) == len(b):
            for x, y in zip(a, b): cnt[x][y] += 1
    tmap = {x: c.most_common(1)[0][0] for x, c in cnt.items()}
    comp_n, co = Counter(), defaultdict(Counter)
    for am, a1, ctry in P.filter(pl.col("am") != "").select("am", "a1", "country").iter_rows():
        c1 = set(a1.split(", "))
        for c in set(am.split(", ")):
            if not any(ch.isdigit() for ch in c):
                comp_n[(ctry, c)] += 1; co[(ctry, c)].update(c1)
    smap = {}
    for key, n in comp_n.items():
        if n >= 500:
            c = key[1]; t, k = co[key].most_common(1)[0]
            if co[key][c] / n >= 0.80: t, k = c, co[key][c]
            if k / n >= 0.80: smap[f"{key[0]}|{c}"] = t
    json.dump(tmap, open(f"{W}/translit.json", "w"), ensure_ascii=False); json.dump(smap, open(f"{W}/state_map.json", "w"), ensure_ascii=False)
    print("tables: translit", len(tmap), "state_map", len(smap), round(time.time() - T0), flush=True)
    # test US/IN: all S1 + all vendors (v1 norm + name_latin); keep global di / qi
    t1 = rd(f"{RAW}/test/test_source1.tsv").with_row_index("di")
    t23 = pl.concat([rd(f"{RAW}/test/test_source2.tsv").with_columns(pl.lit(2).alias("src")), rd(f"{RAW}/test/test_source3.tsv").with_columns(pl.lit(3).alias("src"))]).with_row_index("qi")
    d = t1.filter(pl.col("country") != "France"); q = t23.filter(pl.col("country") != "France")
    nd = normalise(d, pool).with_columns(d["di"].cast(pl.Int32)); nq = normalise(q, pool).with_columns(q["qi"].cast(pl.Int32), q["src"])
tl = lambda df: df.with_columns(pl.col("name_clean").map_elements(lambda s: to_latin(s, tmap), return_dtype=pl.Utf8).alias("name_latin"))
nd, nq = tl(nd), tl(nq)
def texts(df, p):
    return df.with_columns((pl.lit(p) + pl.col("name_latin") + " | " + pl.col("addr_clean")).alias("text_full"),
                           (pl.lit(p) + pl.col("name_latin")).alias("text_name"), (pl.lit(p) + pl.col("addr_clean")).alias("text_addr"))
texts(nd, "passage: ").write_parquet(f"{W}/usin_s1.parquet"); texts(nq, "query: ").write_parquet(f"{W}/usin_q.parquet")
print("done", nd.height, nq.height, round(time.time() - T0), flush=True)
