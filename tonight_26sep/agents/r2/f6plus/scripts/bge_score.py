"""F6 ce2.py `score` equivalent (single GPU): usage bge_score.py <model_dir> <field> <pairs.parquet qi,di> <q_texts.parquet qi,text_full> <d_texts.parquet di,text_full> <out.parquet>
view()/enc() copied from F6 src/v2/ce2.py; bf16 autocast, fp16 logits, length-sorted batches."""
import sys, time, numpy as np, polars as pl, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
MP, FIELD, PP, QP, DP, OUT = sys.argv[1:7]; MAXLEN = 128; BS = int(__import__("os").environ.get("BS", 512)); T0 = time.time(); dev = "cuda"
CORE_DROP = set("""inc incorporated llc l.l.c ltd limited pvt private corp corporation co company pc p.c pllc lp llp plc
sas sarl sa sci sasu eurl s.a.s s.a s.a.r.l ets services service center centre partners group groupe holdings holding
the and & of france india usa international enterprises""".split())
def view(x):
    if FIELD == "full": return x
    n, _, a = x.partition(" | ")
    if FIELD == "core":
        core = " ".join(w for w in n.split() if w.strip(".,()-") not in CORE_DROP) or n
        return core + " | " + a
    return n if FIELD == "name" else (a or "<no address>")
strip = lambda s: s.str.replace(r"^(query|passage): ", "")
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForSequenceClassification.from_pretrained(MP, num_labels=1, torch_dtype=torch.float32).to(dev).eval()
P = pl.read_parquet(PP, columns=["qi", "di"])
qt = pl.read_parquet(QP, columns=["qi", "text_full"]).with_columns(strip(pl.col("text_full")).alias("t"))
dt = pl.read_parquet(DP, columns=["di", "text_full"]).with_columns(strip(pl.col("text_full")).alias("t"))
X = P.with_row_index("_r").join(qt.select(pl.col("qi").cast(P["qi"].dtype), pl.col("t").alias("a")), on="qi", how="left").join(
    dt.select(pl.col("di").cast(P["di"].dtype), pl.col("t").alias("b")), on="di", how="left").sort("_r")
assert X["a"].null_count() == 0 and X["b"].null_count() == 0
a = [view(x) for x in X["a"].to_list()]; b = [view(y) for y in X["b"].to_list()]
order = np.argsort([len(x) + len(y) for x, y in zip(a, b)]); out = np.empty(len(a), np.float16); t = time.time()
with torch.no_grad():
    for j in range(0, len(order), BS):
        ix = order[j:j + BS]
        f = {k: v.to(dev) for k, v in tok([a[i] for i in ix], [b[i] for i in ix], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[ix] = model(**f).logits.squeeze(-1).float().cpu().numpy()
        if (j // BS) % 1000 == 0: print(f"{j:,}/{len(order):,} {j / (time.time() - t + 1e-9):,.0f} pairs/s", flush=True)
P.with_columns(pl.Series("ce", out.astype(np.float32))).write_parquet(OUT); print("done", len(out), round(time.time() - T0), flush=True)
