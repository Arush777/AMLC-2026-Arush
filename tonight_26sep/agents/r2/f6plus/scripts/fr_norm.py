"""F6 France rebuild step 1: v1 norm (norm.py) + fr_canon on France test rows -> texts (same format as F6 make_texts / fr_canon).
Row indices: fq = France vendor rows (keep global qi), fd = France S1 rows (keep global di)."""
import sys, time, polars as pl
from multiprocessing import Pool
F6 = "/home/arush/amlc_ws/amlc-scored/v2_F6_0.98725/f6code/team_submission/code/business_entity_resolution/src"
sys.path.insert(0, f"{F6}/v1"); sys.path.insert(0, f"{F6}/v2")
from norm import norm_name, norm_addr, to_latin
from fr_canon import fr_addr, fr_name
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; RAW = "/home/arush/amlc_ws/raw/dataset/test"; T0 = time.time()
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
t1 = rd(f"{RAW}/test_source1.tsv").with_row_index("di")
t23 = pl.concat([rd(f"{RAW}/test_source2.tsv").with_columns(pl.lit(2).alias("src")), rd(f"{RAW}/test_source3.tsv").with_columns(pl.lit(3).alias("src"))]).with_row_index("qi")
d = t1.filter(pl.col("country") == "France"); q = t23.filter(pl.col("country") == "France")
with Pool(16) as pool:
    nd = normalise(d, pool).with_columns(d["di"]); nq = normalise(q, pool).with_columns(q["qi"], q["src"])
print("normalised", nd.height, nq.height, "indic", nd["is_indic"].sum(), nq["is_indic"].sum(), time.time() - T0)
def canon(df):
    df = df.with_columns(pl.col("name_clean").alias("name_latin"))   # to_latin is identity for non-Indic names
    return df.with_columns(pl.col("addr_clean").map_elements(fr_addr, return_dtype=pl.String).alias("addr_clean"),
                           pl.col("name_clean").map_elements(fr_name, return_dtype=pl.String).alias("name_clean"),
                           pl.col("name_latin").map_elements(fr_name, return_dtype=pl.String).alias("name_latin"))
nd = canon(nd); nq = canon(nq)
def texts(df, p):
    return df.with_columns((pl.lit(p) + pl.col("name_latin") + " | " + pl.col("addr_clean")).alias("text_full"),
                           (pl.lit(p) + pl.col("name_latin")).alias("text_name"), (pl.lit(p) + pl.col("addr_clean")).alias("text_addr"))
texts(nd, "passage: ").write_parquet(f"{W}/fr/s1.parquet"); texts(nq, "query: ").write_parquet(f"{W}/fr/q.parquet")
print(texts(nq, "query: ").select("text_full").head(5)); print("done", time.time() - T0)
