"""Label-free QA of a decision set vs F6: examples + simple pattern counts for added/removed pairs.
usage: qa_changes.py <decisions.parquet s1_id,cand_id> <country: usin|France>"""
import sys, re, polars as pl
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"; N = "/home/arush/amlc_ws/blocks/norm"
path, which = sys.argv[1], sys.argv[2]
new = pl.read_parquet(path).select("s1_id", "cand_id")
F6 = pl.read_parquet(f"{W}/f6_sub_pairs.parquet").select(pl.col("s1").alias("s1_id"), pl.col("v").alias("cand_id"), "country")
F6 = F6.filter(pl.col("country") == "France") if which == "France" else F6.filter(pl.col("country") != "France")
F6 = F6.select("s1_id", "cand_id")
add = new.join(F6, on=["s1_id", "cand_id"], how="anti"); rem = F6.join(new, on=["s1_id", "cand_id"], how="anti")
def texts(tabs):
    d = pl.concat([pl.read_parquet(f"{N}/{t}.parquet", columns=["entity_id", "raw_name", "raw_address"]) for t in tabs])
    return d
t1 = texts(["t1"]).rename({"entity_id": "s1_id", "raw_name": "n1", "raw_address": "a1"})
tv = texts(["t2", "t3"]).rename({"entity_id": "cand_id", "raw_name": "nv", "raw_address": "av"})
DECOY = re.compile(r"\b(participations|holding|distribution|associ[eé]s|international|trading|holdings|partners|enterprises)\b", re.I)
num = lambda s: re.findall(r"\d+", s or "")
pl.Config.set_fmt_str_lengths(60); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(12)
for nm, d in (("ADDED", add), ("REMOVED", rem)):
    d = d.join(t1, on="s1_id", how="left").join(tv, on="cand_id", how="left")
    dec = [bool(DECOY.search(v or "")) and not DECOY.search(s or "") for v, s in zip(d["nv"].to_list(), d["n1"].to_list())]
    samename = [(v or "").strip().lower() == (s or "").strip().lower() for v, s in zip(d["nv"].to_list(), d["n1"].to_list())]
    numdiff = [bool(num(a)) and bool(num(b)) and num(a)[0] != num(b)[0] for a, b in zip(d["a1"].to_list(), d["av"].to_list())]
    noaddr = [not (b or "").strip() for b in d["av"].to_list()]
    n = max(d.height, 1)
    print(f"{nm}: {d.height:,} pairs | vendor adds decoy-type word {sum(dec)/n:.3f} | identical raw name {sum(samename)/n:.3f} | "
          f"first number differs {sum(numdiff)/n:.3f} | vendor no address {sum(noaddr)/n:.3f}")
    print(d.sample(min(10, d.height), seed=1).select("n1", "a1", "nv", "av"))
