"""F6 France rebuild step 3 (CPU): BM25 name/addr top-20 France vendors -> France S1 (F6 sparse_cands.py via sparse.retrieve)."""
import sys, time, numpy as np, polars as pl
sys.path.insert(0, "/home/arush/amlc_ws/amlc-scored/v2_F6_0.98725/f6code/team_submission/code/business_entity_resolution/src/v1")
from sparse import retrieve
W = "/home/arush/amlc_ws/agents/r2/f6plus/work/fr"; T0 = time.time()
strip = lambda s: s.str.replace(r"^(query|passage): ", "")
q = pl.read_parquet(f"{W}/q.parquet", columns=["qi", "text_name", "text_addr"]); d = pl.read_parquet(f"{W}/s1.parquet", columns=["di", "text_name", "text_addr"])
dids = d["di"].cast(pl.Int64).to_numpy()
for ch, field in (("bm25_name", "text_name"), ("bm25_addr", "text_addr")):
    idx, sc, st = retrieve(strip(q[field]).to_list(), strip(d[field]).to_list(), "bm25", 20, procs=16)
    np.savez(f"{W}/{ch}.npz", qi=q["qi"].cast(pl.Int64).to_numpy(), idx=np.where(idx >= 0, dids[np.maximum(idx, 0)], -1).astype(np.int32), score=sc.astype(np.float16))
    print(ch, st, round(time.time() - T0), flush=True)
