"""Local Qwen3.5-4B LLM cross-encoder scoring (model code identical to ~/amlc_ws/code/q35_fr_job.py scoring path; local files only,
no Hub IO). usage: q35_score_local.py <in.parquet> <out_dir> <adapter: pr|us> ; input needs text_a (S1), text_b (vendor) + key cols.
Writes <out_dir>/part_<k>.parquet (key cols + llm_logit), restartable."""
import os, sys, time, glob, itertools, numpy as np, polars as pl, torch
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from safetensors.torch import load_file
from peft import PeftModel
INP, OUT, AD = sys.argv[1], sys.argv[2], sys.argv[3]
PART = int(os.environ.get("PART", 200_000)); SBS = int(os.environ.get("SBS", 1024)); MAXLEN = 128; PADMULT = 16
HUB = "/home/arush/amlc_ws/hf/hub"
BASE = glob.glob(f"{HUB}/models--Qwen--Qwen3.5-4B/snapshots/*")[0]
ADIR = glob.glob(f"{HUB}/models--Arushhh--xw-q35-{AD}/snapshots/*")[0]
os.makedirs(OUT, exist_ok=True); T0 = time.time(); dev = "cuda"
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time() - T0:5.0f}s]', *a, flush=True)
torch.backends.cuda.matmul.allow_tf32 = True
tok = AutoTokenizer.from_pretrained(BASE); PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
tpool = ThreadPoolExecutor(8)
def tokenize(df):
    A = ('A: ' + df['text_a'].fill_null('')).to_list(); B = ('\nB: ' + df['text_b'].fill_null('')).to_list(); C = 20000
    encs = list(tpool.map(lambda i: tok(A[i:i + C], B[i:i + C], truncation='longest_first', max_length=MAXLEN)['input_ids'], range(0, len(A), C)))
    ids = [x for e in encs for x in e]; L = np.fromiter((len(x) for x in ids), dtype=np.int64, count=len(ids))
    flat = np.fromiter(itertools.chain.from_iterable(ids), dtype=np.int32, count=int(L.sum()))
    off = np.zeros(len(L), dtype=np.int64); off[1:] = np.cumsum(L)[:-1]
    return flat, off, L
def make_batch(tk, j):
    flat, off, L = tk; m = int(L[j].max()); m = -(-m // PADMULT) * PADMULT
    arr = np.full((len(j), m), PAD, dtype=np.int64); msk = np.zeros((len(j), m), dtype=np.int64)
    for r, k in enumerate(j):
        arr[r, :L[k]] = flat[off[k]:off[k] + L[k]]; msk[r, :L[k]] = 1
    return torch.from_numpy(arr).pin_memory(), torch.from_numpy(msk).pin_memory(), torch.from_numpy(L[j] - 1)
def text_backbone(m): return m.model.language_model if hasattr(m.model, 'language_model') else m.model
def fwd(backbone, head, ids, msk, last):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = backbone(input_ids=ids, attention_mask=msk, use_cache=False).last_hidden_state
    return head(h[torch.arange(h.shape[0], device=dev), last].float()).squeeze(-1)
@torch.no_grad()
def score_tk(backbone, head, tk, bs=SBS):
    order = np.argsort(tk[2], kind='stable'); chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    out = np.zeros(len(order), dtype=np.float32); bpool = ThreadPoolExecutor(2); futs = {}
    for n in range(min(4, len(chunks))): futs[n] = bpool.submit(make_batch, tk, chunks[n])
    for n, j in enumerate(chunks):
        ids, msk, last = futs.pop(n).result()
        if n + 4 < len(chunks): futs[n + 4] = bpool.submit(make_batch, tk, chunks[n + 4])
        out[j] = fwd(backbone, head, ids.to(dev, non_blocking=True), msk.to(dev, non_blocking=True), last.to(dev)).float().cpu().numpy()
    bpool.shutdown(); return out
base = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1, dtype=torch.bfloat16, attn_implementation='sdpa')
base.config.pad_token_id = PAD; base.config.use_cache = False
try: base.config.get_text_config().use_cache = False
except Exception: pass
model = PeftModel.from_pretrained(base, ADIR).merge_and_unload()
hw = load_file(f'{ADIR}/score_head.safetensors')['weight']
model.score = torch.nn.Linear(hw.shape[1], 1, bias=False); model.score.weight.data = hw.float()
model = model.to(dev).eval(); backbone, head = text_backbone(model), model.score
log('model ready', AD, ADIR)
df = pl.read_parquet(INP); keys = [c for c in df.columns if c not in ('text_a', 'text_b')]
log('input', INP, df.height, 'keys', keys)
for k, a in enumerate(range(0, df.height, PART)):
    dest = f'{OUT}/part_{k:04d}.parquet'
    if os.path.exists(dest): log('skip', dest); continue
    part = df.slice(a, PART); t = time.time(); tk = tokenize(part); tt = time.time() - t; s = score_tk(backbone, head, tk); ts = time.time() - t - tt
    part.select(keys).with_columns(pl.Series('llm_logit', s)).write_parquet(dest + '.tmp'); os.replace(dest + '.tmp', dest)
    log(f'SCORED {dest}: {part.height:,} pairs, tok {tt:.0f}s, {part.height / ts:,.0f} pairs/s, mean len {tk[2].mean():.1f}, share>0 {(s > 0).mean():.4f}')
log('ALL_DONE')
