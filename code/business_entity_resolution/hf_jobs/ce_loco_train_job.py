"""HF Job (a100-large): fine-tune a cross-encoder on ONE country's pairs for the leave-one-country-out test
(exp26/ce_loco). Copy of ce_train_job.py with parametrised paths: training pairs TRAIN (e.g.
exp26/ce_loco/train_pairs_US.parquet, S1 outside the 300k LOCO universe, stock-e5 hard negatives), 1 epoch, BCE on the
single logit, bf16 autocast. Validation AUC / logloss is logged on the training country's val split ('own') and on the
OTHER country's val split ('other', env OTHER = the other country's train_pairs file, val split only, never trained on).
Pushes the model to OUT_REPO (public unless PRIVATE=1).
Env: TRAIN, OTHER, BASE, LR, BS, MAXLEN, EPOCHS, OUT_REPO, PRIVATE."""
import os, time, math, numpy as np, polars as pl, torch
from huggingface_hub import hf_hub_download, HfApi
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
TOK = os.environ['HF_TOKEN']; REPO = 'Arushhh/amlc-work'; OUT = os.environ['OUT_REPO']; T0 = time.time()
TRAIN, OTHER = os.environ['TRAIN'], os.environ.get('OTHER', '')
BASE = os.environ.get('BASE', 'BAAI/bge-reranker-base'); LR = float(os.environ.get('LR', 2e-5)); BS = int(os.environ.get('BS', 128))
MAXLEN = int(os.environ.get('MAXLEN', 128)); EPOCHS = float(os.environ.get('EPOCHS', 1)); PRIVATE = os.environ.get('PRIVATE', '0') == '1'
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:5.0f}s]', *a, flush=True)
log('config', dict(TRAIN=TRAIN, OTHER=OTHER, BASE=BASE, LR=LR, BS=BS, MAXLEN=MAXLEN, EPOCHS=EPOCHS, OUT=OUT, PRIVATE=PRIVATE), torch.cuda.get_device_name(0))
d = pl.read_parquet(hf_hub_download(REPO, TRAIN, repo_type='dataset', token=TOK))
tr = d.filter(pl.col('split') == 'train'); vals = {'own': d.filter(pl.col('split') == 'val')}
if OTHER: vals['other'] = pl.read_parquet(hf_hub_download(REPO, OTHER, repo_type='dataset', token=TOK)).filter(pl.col('split') == 'val')
log('train pairs', tr.height, 'pos share', round(tr['label'].mean(), 3), 'val', {k: v.height for k, v in vals.items()})
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).cuda()
log('model params', sum(p.numel() for p in model.parameters()))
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
    model.eval(); order = np.argsort((df['text_a'].str.len_chars() + df['text_b'].str.len_chars()).to_numpy())
    sdf = df[order]; out = np.zeros(df.height, dtype=np.float32)
    for enc, _, j in batches(sdf, bs, False):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out[order[j]] = model(**enc).logits.float().squeeze(-1).cpu().numpy()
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
log('val before training {own,other: (AUC, logloss)}', val_metrics()); step = 0; model.train(); t = time.time()
for ep in range(int(math.ceil(EPOCHS))):
    for enc, y, _ in batches(tr, BS, True, seed=ep):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = lossf(model(**enc).logits.float().squeeze(-1), y)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True); step += 1
        if step % 200 == 0: log(f'step {step}/{steps} loss {loss.item():.4f} {step / (time.time() - t):.2f} it/s')
        if step in (steps // 4, steps // 2, 3 * steps // 4): log(f'val @ {step}/{steps}', val_metrics())
        if step >= steps: break
log('VAL_FINAL {own,other: (AUC, logloss)}', val_metrics())
os.makedirs('/workspace/ce_model', exist_ok=True); model.save_pretrained('/workspace/ce_model'); tok.save_pretrained('/workspace/ce_model')
api = HfApi(token=TOK); api.create_repo(OUT, private=PRIVATE, exist_ok=True)
api.upload_folder(folder_path='/workspace/ce_model', repo_id=OUT, commit_message=f'cross-encoder {BASE} 1 epoch lr {LR} on {TRAIN}')
log('CE_TRAIN_DONE pushed model to', OUT)
