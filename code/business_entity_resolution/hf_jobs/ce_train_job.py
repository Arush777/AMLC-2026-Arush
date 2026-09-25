"""HF Job (a100-large): fine-tune a cross-encoder (BAAI/bge-reranker-base, MIT, XLM-R base) on Arushhh/amlc-work
ce/train_pairs.parquet (S1 text, record text, label; S1 outside the 300k evaluated universe), 1 epoch, BCE on the single
logit. Pushes the model to Arushhh/amlc-ce (private), then scores ce/score_heldout.parquet -> ce/scores/heldout.parquet.
Env: BASE, LR, BS, MAXLEN, EPOCHS."""
import os, time, math, numpy as np, polars as pl, torch
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
TOK = os.environ['HF_TOKEN']; REPO = 'Arushhh/amlc-work'; OUT = os.environ.get('OUT_REPO', 'Arushhh/amlc-ce'); T0 = time.time()
BASE = os.environ.get('BASE', 'BAAI/bge-reranker-base'); LR = float(os.environ.get('LR', 2e-5)); BS = int(os.environ.get('BS', 128))
MAXLEN = int(os.environ.get('MAXLEN', 128)); EPOCHS = float(os.environ.get('EPOCHS', 1))
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:5.0f}s]', *a, flush=True)
d = pl.read_parquet(hf_hub_download(REPO, 'ce/train_pairs.parquet', repo_type='dataset', token=TOK)).with_columns(pl.lit('orig').alias('src'))
ORIG_N = int(os.environ.get('ORIG_N', 0)); EXTRA = os.environ.get('EXTRA', '')
if ORIG_N: d = pl.concat([d.filter(pl.col('split') == 'train').sample(ORIG_N, seed=7), d.filter(pl.col('split') == 'val')])
if EXTRA:  # e.g. ce/train_pairs_fr.parquet (Frenchified US training pairs)
    x = pl.read_parquet(hf_hub_download(REPO, EXTRA, repo_type='dataset', token=TOK)).with_columns(pl.lit('extra').alias('src'))
    d = pl.concat([d, x.select(d.columns)])
tr, va = d.filter(pl.col('split') == 'train'), d.filter(pl.col('split') == 'val')
log('pairs', tr.group_by('src').len().to_dicts(), 'val', va.group_by('src').len().to_dicts(), 'pos share', round(tr['label'].mean(), 3))
INIT = os.environ.get('INIT', BASE)  # warm start (e.g. Arushhh/amlc-ce) or the base reranker
ipath = INIT if INIT == BASE else snapshot_download(INIT, token=TOK, local_dir='/workspace/init')
tok = AutoTokenizer.from_pretrained(ipath)
model = AutoModelForSequenceClassification.from_pretrained(ipath, num_labels=1).cuda()
def batches(df, bs, shuffle, seed=0):
    idx = np.arange(df.height)
    if shuffle: np.random.default_rng(seed).shuffle(idx)
    A, B, Y = df['text_a'].to_list(), df['text_b'].to_list(), df['label'].to_numpy() if 'label' in df.columns else None
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        enc = tok([A[k] for k in j], [B[k] for k in j], truncation='longest_first', max_length=MAXLEN, padding=True, return_tensors='pt')
        yield {k: v.cuda(non_blocking=True) for k, v in enc.items()}, (torch.tensor(Y[j], dtype=torch.float32).cuda() if Y is not None else None), j
@torch.no_grad()
def score(df, bs=1024):
    model.eval(); lens = (df['text_a'].str.len_chars() + df['text_b'].str.len_chars()).to_numpy(); order = np.argsort(lens)
    sdf = df[order]; out = np.zeros(df.height, dtype=np.float32); done = 0; t = time.time()
    for enc, _, j in batches(sdf, bs, False):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out[order[j]] = model(**enc).logits.float().squeeze(-1).cpu().numpy()
        done += len(j)
        if done % (bs * 500) < bs: log(f'   scored {done:,}/{df.height:,} ({done / (time.time() - t):,.0f} pairs/s)')
    model.train(); return out
def val_metrics():
    from sklearn.metrics import roc_auc_score, log_loss
    out = {}
    for g in va['src'].unique().to_list():
        v = va.filter(pl.col('src') == g); s = score(v); y = v['label'].to_numpy(); p = 1 / (1 + np.exp(-s))
        out[g] = (round(roc_auc_score(y, s), 5), round(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)), 5))
    return out
steps = int(math.ceil(tr.height / BS) * EPOCHS)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, fused=True)
sch = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps); lossf = torch.nn.BCEWithLogitsLoss()
log('val before training (AUC, logloss)', val_metrics()); step = 0; model.train(); t = time.time()
for ep in range(int(math.ceil(EPOCHS))):
    for enc, y, _ in batches(tr, BS, True, seed=ep):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = lossf(model(**enc).logits.float().squeeze(-1), y)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 200 == 0: log(f'step {step}/{steps} loss {loss.item():.4f} {step / (time.time() - t):.2f} it/s')
        if step in (steps // 4, steps // 2, 3 * steps // 4): log(f'val @ {step}/{steps} (AUC, logloss)', val_metrics())
        if step >= steps: break
log('val final (AUC, logloss)', val_metrics())
os.makedirs('/workspace/ce_model', exist_ok=True); model.save_pretrained('/workspace/ce_model'); tok.save_pretrained('/workspace/ce_model')
api = HfApi(token=TOK); api.create_repo(OUT, private=True, exist_ok=True)
api.upload_folder(folder_path='/workspace/ce_model', repo_id=OUT, commit_message=f'cross-encoder {BASE} 1 epoch'); log('PUSHED model to', OUT)
if os.environ.get('SKIP_HELDOUT') == '1': log('CE_TRAIN_DONE (held-out scoring skipped)'); raise SystemExit(0)
ho = pl.read_parquet(hf_hub_download(REPO, 'ce/score_heldout.parquet', repo_type='dataset', token=TOK))
s = score(ho); ho.select('s1_id', 'cand_id').with_columns(pl.Series('ce_logit', s)).write_parquet('/workspace/heldout.parquet')
api.upload_file(path_or_fileobj='/workspace/heldout.parquet', path_in_repo='ce/scores/heldout.parquet', repo_id=REPO, repo_type='dataset'); log('CE_TRAIN_DONE heldout scored', ho.height)
