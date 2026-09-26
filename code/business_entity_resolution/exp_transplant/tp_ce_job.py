"""HF Job (a100-large), exp26/transplant: fine-tune a cross-encoder on a pair file, report validation AUC / logloss on
named validation sets, push the model (private), then score pair files and upload the logits.
Copy of hf_jobs/ce_loco_train_job.py + ce_loco_score_job.py with repo-qualified paths ('repo:path').
Env:
  TRAIN        repo:path of a parquet with s1_id, cand_id, label, split ('train'/'val'), text_a, text_b[, src]
  EXTRA        optional comma list of repo:path parquets appended to TRAIN (same columns)
  VALS         comma list name=repo:path[@split]  (default split 'val'); e.g. india=Arushhh/amlc-work:exp26/ce_loco/train_pairs_India.parquet
  INIT         model to start from (default BASE = BAAI/bge-reranker-base); a private repo is snapshot-downloaded
  LR BS MAXLEN EPOCHS SEED   (2e-5, 128, 128, 1, 0)
  OUT_REPO     model repo (private)
  SCORE        comma list repo:path of pair files (s1_id, cand_id, text_a, text_b) to score after training
  SCORE_DEST   repo:dir where scores go as <dir>/<basename>
Validation sets are never trained on (their rows are removed from the training rows by (s1_id, cand_id))."""
import os, time, math, numpy as np, polars as pl, torch
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
TOK = os.environ['HF_TOKEN']; T0 = time.time()
BASE = os.environ.get('BASE', 'BAAI/bge-reranker-base'); INIT = os.environ.get('INIT', BASE)
LR = float(os.environ.get('LR', 2e-5)); BS = int(os.environ.get('BS', 128)); MAXLEN = int(os.environ.get('MAXLEN', 128))
EPOCHS = float(os.environ.get('EPOCHS', 1)); SEED = int(os.environ.get('SEED', 0)); OUT = os.environ['OUT_REPO']
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:5.0f}s]', *a, flush=True)
def get(spec):
    repo, path = spec.split(':', 1)
    return pl.read_parquet(hf_hub_download(repo, path, repo_type='dataset', token=TOK))
torch.manual_seed(SEED)
log('config', dict(TRAIN=os.environ['TRAIN'], EXTRA=os.environ.get('EXTRA', ''), INIT=INIT, LR=LR, BS=BS, MAXLEN=MAXLEN, EPOCHS=EPOCHS, OUT=OUT), torch.cuda.get_device_name(0))
cols = ['s1_id', 'cand_id', 'label', 'split', 'text_a', 'text_b', 'src']
def norm(df, tag):
    if 'src' not in df.columns:
        df = df.with_columns(pl.lit(tag).alias('src'))
    return df.with_columns(pl.col('label').cast(pl.Float32)).select(cols)
d = norm(get(os.environ['TRAIN']), 'train')
for i, spec in enumerate(x for x in os.environ.get('EXTRA', '').split(',') if x):
    d = pl.concat([d, norm(get(spec), f'extra{i}')])
vals = {}
for spec in (x for x in os.environ.get('VALS', '').split(',') if x):
    name, rest = spec.split('=', 1)
    sp = 'val'
    if '@' in rest:
        rest, sp = rest.rsplit('@', 1)
    vals[name] = get(rest).filter(pl.col('split') == sp)
tr = d.filter(pl.col('split') == 'train')
for name, v in vals.items():
    tr = tr.join(v.select('s1_id', 'cand_id'), on=['s1_id', 'cand_id'], how='anti')
log('train pairs', tr.height, tr.group_by('src').agg(pl.len(), pl.col('label').mean().round(4)).sort('src').to_dicts(),
    'val', {k: v.height for k, v in vals.items()})
ipath = INIT if INIT == BASE else snapshot_download(INIT, token=TOK, local_dir='/workspace/init')
tok = AutoTokenizer.from_pretrained(ipath)
model = AutoModelForSequenceClassification.from_pretrained(ipath, num_labels=1).cuda()
pool = ThreadPoolExecutor(4)
def enc(A, B, j):
    return tok([A[k] for k in j], [B[k] for k in j], truncation='longest_first', max_length=MAXLEN, padding=True, return_tensors='pt')
@torch.no_grad()
def score(df, bs=1024, every=0, tag=''):
    model.eval(); order = np.argsort((df['text_a'].str.len_chars() + df['text_b'].str.len_chars()).to_numpy())
    A, B = df['text_a'].to_list(), df['text_b'].to_list(); chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    out = np.zeros(df.height, dtype=np.float32); futs = [pool.submit(enc, A, B, chunks[i]) for i in range(min(8, len(chunks)))]; t = time.time()
    for n, j in enumerate(chunks):
        e = futs[n].result(); futs[n] = None
        if n + 8 < len(chunks): futs.append(pool.submit(enc, A, B, chunks[n + 8]))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out[j] = model(**{k: v.cuda(non_blocking=True) for k, v in e.items()}).logits.float().squeeze(-1).cpu().numpy()
        if every and n % every == 0: log(f'  {tag} scored {min((n + 1) * bs, df.height):,}/{df.height:,} ({min((n + 1) * bs, df.height) / (time.time() - t):,.0f} pairs/s)')
    model.train(); return out
def val_metrics():
    from sklearn.metrics import roc_auc_score, log_loss
    out = {}
    for g, v in vals.items():
        s = score(v); y = v['label'].to_numpy(); p = 1 / (1 + np.exp(-s))
        out[g] = (round(roc_auc_score(y, s), 5), round(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)), 5))
    return out
steps = int(math.ceil(tr.height / BS) * EPOCHS)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01, fused=True)
sch = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps); lossf = torch.nn.BCEWithLogitsLoss()
log('val before training {name: (AUC, logloss)}', val_metrics()); step = 0; model.train(); t = time.time()
A, B, Y = tr['text_a'].to_list(), tr['text_b'].to_list(), tr['label'].to_numpy()
for ep in range(int(math.ceil(EPOCHS))):
    idx = np.arange(tr.height); np.random.default_rng(ep).shuffle(idx)
    chunks = [idx[i:i + BS] for i in range(0, len(idx), BS)]
    futs = [pool.submit(enc, A, B, chunks[i]) for i in range(min(8, len(chunks)))]
    for n, j in enumerate(chunks):
        e = futs[n].result(); futs[n] = None
        if n + 8 < len(chunks): futs.append(pool.submit(enc, A, B, chunks[n + 8]))
        y = torch.tensor(Y[j], dtype=torch.float32).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = lossf(model(**{k: v.cuda(non_blocking=True) for k, v in e.items()}).logits.float().squeeze(-1), y)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 500 == 0: log(f'step {step}/{steps} loss {loss.item():.4f} {step / (time.time() - t):.2f} it/s')
        if step == steps // 2: log(f'val @ {step}/{steps}', val_metrics())
        if step >= steps: break
log('VAL_FINAL {name: (AUC, logloss)}', val_metrics())
os.makedirs('/workspace/ce_model', exist_ok=True); model.save_pretrained('/workspace/ce_model'); tok.save_pretrained('/workspace/ce_model')
api = HfApi(token=TOK); api.create_repo(OUT, private=True, exist_ok=True)
api.upload_folder(folder_path='/workspace/ce_model', repo_id=OUT, commit_message=f'cross-encoder from {INIT} lr {LR} on {os.environ["TRAIN"]} + {os.environ.get("EXTRA", "")}')
log('PUSHED model to', OUT)
dest = os.environ.get('SCORE_DEST', '')
for spec in (x for x in os.environ.get('SCORE', '').split(',') if x):
    df = get(spec); log('scoring', spec, df.height); t = time.time()
    s = score(df, every=500, tag=os.path.basename(spec))
    df.select('s1_id', 'cand_id').with_columns(pl.Series('ce_logit', s)).write_parquet('/workspace/out.parquet')
    drepo, ddir = dest.split(':', 1)
    api.upload_file(path_or_fileobj='/workspace/out.parquet', path_in_repo=f'{ddir}/{os.path.basename(spec.split(":", 1)[1])}', repo_id=drepo, repo_type='dataset')
    log('SCORED', spec, '->', f'{dest}/{os.path.basename(spec.split(":", 1)[1])}', f'{df.height / (time.time() - t):,.0f} pairs/s')
log('TP_JOB_DONE')
