"""F6 France rebuild step 2 (GPU): e5-small-ft encode (mean pooling + L2, max_seq_length 64, fp16 = sentence-transformers equivalent)
of France S1/vendor texts (3 fields), then dense top-20 (text_full) France vendors -> France S1, keep within 0.15 of best (F6 cands.py),
cos_n / cos_a for kept pairs. Output work/fr/dense_pairs.parquet: qi, di (global), r_df, cos_f, cos_n, cos_a."""
import time, numpy as np, polars as pl, torch
from transformers import AutoTokenizer, AutoModel
W = "/home/arush/amlc_ws/agents/r2/f6plus/work/fr"; MP = "/home/arush/amlc_ws/f6/models/retriever_e5-small_finetuned"
T0 = time.time(); dev = "cuda"
tok = AutoTokenizer.from_pretrained(MP); model = AutoModel.from_pretrained(MP, dtype=torch.float16).to(dev).eval()
@torch.no_grad()
def encode(texts, bs=1024):
    order = np.argsort([len(t) for t in texts]); out = np.empty((len(texts), 384), np.float16)
    for i in range(0, len(texts), bs):
        ix = order[i:i + bs]
        f = tok([texts[j] for j in ix], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
        h = model(**f).last_hidden_state
        m = f["attention_mask"].unsqueeze(-1).to(h.dtype)
        e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        e = torch.nn.functional.normalize(e.float(), p=2, dim=1)
        out[ix] = e.cpu().numpy().astype(np.float16)
    return out
s1 = pl.read_parquet(f"{W}/s1.parquet"); q = pl.read_parquet(f"{W}/q.parquet")
E = {}
for nm, df in (("d", s1), ("q", q)):
    for f in ("text_full", "text_name", "text_addr"):
        E[(nm, f)] = encode(df[f].to_list()); print(nm, f, E[(nm, f)].shape, round(time.time() - T0), flush=True)
np.savez(f"{W}/emb.npz", **{f"{a}_{b}": v for (a, b), v in E.items()})
D = torch.from_numpy(E[("d", "text_full")].astype(np.float32)).to(dev); Qf = E[("q", "text_full")]
K = 20; n = len(Qf); idx = np.empty((n, K), np.int32); sc = np.empty((n, K), np.float16)
for lo in range(0, n, 8192):
    x = torch.from_numpy(Qf[lo:lo + 8192].astype(np.float32)).to(dev)
    s, i = torch.topk(x @ D.T, K, dim=1); idx[lo:lo + 8192] = i.cpu().numpy(); sc[lo:lo + 8192] = s.cpu().numpy().astype(np.float16)
scf = sc.astype(np.float32); keep = (scf[:, :1] - scf <= 0.15)
rows, cols = np.nonzero(keep)
qi_g = q["qi"].to_numpy(); di_g = s1["di"].to_numpy()
P = pl.DataFrame({"qloc": rows.astype(np.int32), "dloc": idx[rows, cols].astype(np.int32), "r_df": (cols + 1).astype(np.int16), "cos_f": scf[rows, cols]})
for f, nm in (("text_name", "cos_n"), ("text_addr", "cos_a")):
    a = E[("q", f)][P["qloc"].to_numpy()].astype(np.float32); b = E[("d", f)][P["dloc"].to_numpy()].astype(np.float32)
    P = P.with_columns(pl.Series(nm, (a * b).sum(1)))
P = P.with_columns(pl.Series("qi", qi_g[P["qloc"].to_numpy()]), pl.Series("di", di_g[P["dloc"].to_numpy()]))
P.write_parquet(f"{W}/dense_pairs.parquet")
print("pairs", P.height, "per record", P.height / n, "time", round(time.time() - T0))
