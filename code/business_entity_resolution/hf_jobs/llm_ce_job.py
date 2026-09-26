"""HF Job (exp26/llm_ce): LLM cross-encoder = Qwen/Qwen3-4B (Apache-2.0) + LoRA (r 16, alpha 32, dropout 0.05, all
attention + MLP projections) + a trainable fp32 linear head on the hidden state of the LAST real token (right padding),
one logit, BCE. Input 'A: <text_a>\nB: <text_b>' (text = raw_name | raw_address as scripts/ce_prep.py), <= MAXLEN
tokens (longest-first truncation of the two sides). bf16 autocast for the backbone, fp32 head.
Modes (both may run in one job):
  TRAIN=<path in TRAIN_REPO> -> 1 epoch on split=='train' (first N_TRAIN rows if set), AUC/logloss on split=='val'
      ('own') and on OTHER's val split ('other', never trained on) at 50% and at the end; pushes the adapter + fp32 head
      to OUT_REPO (created PRIVATE) and keeps the model for scoring.
  ADAPTER=<repo> -> load a trained adapter + head instead of training (score-only job); CHECK=<path> re-scores that
      file's val split and logs AUC (loading-path check).
  INPUTS=a.parquet,b.parquet (paths in IO_REPO, columns s1_id, cand_id, text_a, text_b) -> rows i % NSHARD == SHARD,
      in parts of PART rows; each part -> IO_REPO OUT_DIR/<input stem>/s<SHARD>p<k>.parquet (s1_id, cand_id, llm_logit);
      parts already on the hub are skipped (restartable).
LoRA is merged into the bf16 weights before scoring. Logs pairs/s for training and scoring."""
import os, time, math, json, itertools, numpy as np, polars as pl, torch
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from safetensors.torch import save_file, load_file
E = os.environ.get
TOK = os.environ['HF_TOKEN']; IO = E('IO_REPO', 'Arushhh/xw-q4d'); BASE = E('BASE', 'Qwen/Qwen3-4B'); T0 = time.time()
TRAIN, TRAIN_REPO, OTHER, N_TRAIN = E('TRAIN', ''), E('TRAIN_REPO', IO), E('OTHER', ''), int(E('N_TRAIN', 0))
ADAPTER, OUT_REPO, CHECK = E('ADAPTER', ''), E('OUT_REPO', ''), E('CHECK', '')
INPUTS = [x for x in E('INPUTS', '').split(',') if x]; OUT_DIR = E('OUT_DIR', '').rstrip('/')
SHARD, NSHARD, PART = int(E('SHARD', 0)), int(E('NSHARD', 1)), int(E('PART', 400_000))
LR, BS, SBS, MAXLEN, EPOCHS = float(E('LR', 1e-4)), int(E('BS', 64)), int(E('SBS', 1024)), int(E('MAXLEN', 128)), float(E('EPOCHS', 1))
R, ALPHA, SEED = int(E('LORA_R', 16)), int(E('LORA_ALPHA', 32)), int(E('SEED', 0))
NO_MASK = E('NO_MASK', '0') == '1'  # scoring only: right padding + causal attention -> the mask cannot change real tokens; None = flash SDPA path
torch.backends.cuda.matmul.allow_tf32 = True; torch.manual_seed(SEED)
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time() - T0:5.0f}s]', *a, flush=True)
api = HfApi(token=TOK); dev = 'cuda'
log('config', {k: v for k, v in dict(BASE=BASE, IO=IO, TRAIN=TRAIN, TRAIN_REPO=TRAIN_REPO, OTHER=OTHER, N_TRAIN=N_TRAIN, ADAPTER=ADAPTER,
    OUT_REPO=OUT_REPO, INPUTS=INPUTS, OUT_DIR=OUT_DIR, SHARD=SHARD, NSHARD=NSHARD, LR=LR, BS=BS, SBS=SBS, MAXLEN=MAXLEN,
    EPOCHS=EPOCHS, R=R, ALPHA=ALPHA).items()}, torch.cuda.get_device_name(0), os.cpu_count(), 'cpus')
tok = AutoTokenizer.from_pretrained(BASE); PAD = tok.pad_token_id
tpool = ThreadPoolExecutor(8); NO_MASK_NOW = False
def tokenize(df):
    """-> (flat int32 ids, offsets, lengths) of 'A: text_a' + '\nB: text_b', longest-first truncation to MAXLEN."""
    A = ('A: ' + df['text_a'].fill_null('')).to_list(); B = ('\nB: ' + df['text_b'].fill_null('')).to_list(); C = 20000
    encs = list(tpool.map(lambda i: tok(A[i:i + C], B[i:i + C], truncation='longest_first', max_length=MAXLEN)['input_ids'],
                          range(0, len(A), C)))
    ids = [x for e in encs for x in e]; L = np.fromiter((len(x) for x in ids), dtype=np.int64, count=len(ids))
    flat = np.fromiter(itertools.chain.from_iterable(ids), dtype=np.int32, count=int(L.sum()))
    off = np.zeros(len(L), dtype=np.int64); off[1:] = np.cumsum(L)[:-1]
    return flat, off, L
def make_batch(tk, j):
    flat, off, L = tk; m = int(L[j].max()); arr = np.full((len(j), m), PAD, dtype=np.int64); msk = np.zeros((len(j), m), dtype=np.int64)
    for r, k in enumerate(j):
        arr[r, :L[k]] = flat[off[k]:off[k] + L[k]]; msk[r, :L[k]] = 1
    return torch.from_numpy(arr).pin_memory(), torch.from_numpy(msk).pin_memory(), torch.from_numpy(L[j] - 1)
def fwd(backbone, head, ids, msk, last, use_mask=True):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = backbone(input_ids=ids, attention_mask=msk if use_mask else None).last_hidden_state
    return head(h[torch.arange(h.shape[0], device=dev), last].float()).squeeze(-1)
@torch.no_grad()
def score_tk(backbone, head, tk, bs=None):
    global NO_MASK_NOW
    bs = bs or SBS; order = np.argsort(tk[2], kind='stable'); chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    out = np.zeros(len(order), dtype=np.float32); bpool = ThreadPoolExecutor(2); futs = {}
    for n in range(min(4, len(chunks))): futs[n] = bpool.submit(make_batch, tk, chunks[n])
    for n, j in enumerate(chunks):
        ids, msk, last = futs.pop(n).result()
        if n + 4 < len(chunks): futs[n + 4] = bpool.submit(make_batch, tk, chunks[n + 4])
        out[j] = fwd(backbone, head, ids.to(dev, non_blocking=True), msk.to(dev, non_blocking=True), last.to(dev), use_mask=not NO_MASK_NOW).float().cpu().numpy()
    bpool.shutdown(); return out
def auc_ll(y, s):
    from sklearn.metrics import roc_auc_score, log_loss
    p = 1 / (1 + np.exp(-s.astype(np.float64)))
    return round(float(roc_auc_score(y, s)), 5), round(float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))), 5)
def load_split(repo, path, split):
    return pl.read_parquet(hf_hub_download(repo, path, repo_type='dataset', token=TOK)).filter(pl.col('split') == split)
base = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
base.config.pad_token_id = PAD; base.config.use_cache = False
log('base loaded', BASE, f'{sum(p.numel() for p in base.parameters()) / 1e9:.3f}B params')
if TRAIN:
    from peft import LoraConfig, get_peft_model
    tr = load_split(TRAIN_REPO, TRAIN, 'train'); tr = tr.head(N_TRAIN) if N_TRAIN else tr
    vals = {'own': load_split(TRAIN_REPO, TRAIN, 'val')}
    if OTHER: vals['other'] = load_split(TRAIN_REPO, OTHER, 'val')
    log('train pairs', tr.height, 'pos share', round(float(tr['label'].mean()), 4), 'val', {k: v.height for k, v in vals.items()})
    t = time.time(); tk_tr = tokenize(tr); tk_val = {k: tokenize(v) for k, v in vals.items()}; y_tr = tr['label'].to_numpy().astype(np.float32)
    log(f'tokenized in {time.time() - t:.0f}s; train tokens/pair mean {tk_tr[2].mean():.1f} p99 {np.percentile(tk_tr[2], 99):.0f} max {tk_tr[2].max()}, '
        f'truncated share {(tk_tr[2] >= MAXLEN).mean():.4f}')
    cfg = LoraConfig(task_type='SEQ_CLS', r=R, lora_alpha=ALPHA, lora_dropout=0.05,
                     target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'], modules_to_save=['score'])
    model = get_peft_model(base, cfg).to(dev)
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad); log(f'trainable params {ntr / 1e6:.2f}M')
    inner = model.base_model.model; backbone, head = inner.model, inner.score
    def val_metrics():
        model.eval(); r = {k: auc_ll(v['label'].to_numpy(), score_tk(backbone, head, tk_val[k])) for k, v in vals.items()}; model.train(); return r
    rng = np.random.default_rng(SEED); batches = []
    for ep in range(int(math.ceil(EPOCHS))):  # bucketed shuffle: sort by length inside mega-chunks of 64 batches
        perm = rng.permutation(len(y_tr)); mb = BS * 64
        for i in range(0, len(perm), mb):
            c = perm[i:i + mb]; c = c[np.argsort(tk_tr[2][c], kind='stable')]
            batches += [c[k:k + BS] for k in range(0, len(c), BS)]
    rng.shuffle(batches); steps = int(len(batches) * EPOCHS / math.ceil(EPOCHS)); batches = batches[:steps]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, fused=True)
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps); lossf = torch.nn.BCEWithLogitsLoss()
    model.train(); t = time.time(); seen = 0; ytr_t = torch.from_numpy(y_tr); bpool = ThreadPoolExecutor(2); futs = {}
    for n in range(min(4, steps)): futs[n] = bpool.submit(make_batch, tk_tr, batches[n])
    run_loss = 0.0
    for step in range(steps):
        ids, msk, last = futs.pop(step).result()
        if step + 4 < steps: futs[step + 4] = bpool.submit(make_batch, tk_tr, batches[step + 4])
        yb = ytr_t[batches[step]].to(dev, non_blocking=True)
        loss = lossf(fwd(backbone, head, ids.to(dev, non_blocking=True), msk.to(dev, non_blocking=True), last.to(dev)), yb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        seen += len(batches[step]); run_loss += loss.item() if step % 20 == 0 else 0.0
        if (step + 1) % 200 == 0:
            log(f'step {step + 1}/{steps} loss(sampled) {run_loss / 10:.4f} lr {sch.get_last_lr()[0]:.2e} train {seen / (time.time() - t):,.0f} pairs/s'); run_loss = 0.0
        if step + 1 == steps // 2:
            tv = time.time(); log(f'VAL @ {step + 1}/{steps} {{own,other: (AUC, logloss)}}', val_metrics(), f'({time.time() - tv:.0f}s)'); t += time.time() - tv
    bpool.shutdown(); train_s = time.time() - t
    log(f'TRAIN_DONE {steps} steps, {seen:,} pairs in {train_s:.0f}s = {seen / train_s:,.0f} pairs/s')
    tv = time.time(); vm = val_metrics(); nval = sum(len(v) for v in tk_val.values())
    log('VAL_FINAL {own,other: (AUC, logloss)}', vm, f'val scoring (unmerged) {nval / (time.time() - tv):,.0f} pairs/s')
    os.makedirs('/workspace/adapter', exist_ok=True); model.save_pretrained('/workspace/adapter')
    save_file({'weight': head.modules_to_save['default'].weight.detach().float().cpu().contiguous()}, '/workspace/adapter/score_head.safetensors')
    json.dump({'base': BASE, 'train': TRAIN, 'n_train': tr.height, 'lr': LR, 'bs': BS, 'maxlen': MAXLEN, 'r': R, 'alpha': ALPHA,
               'val_final': vm, 'train_pairs_per_s': seen / train_s, 'gpu': torch.cuda.get_device_name(0)},
              open('/workspace/adapter/llm_ce_meta.json', 'w'), indent=1)
    if OUT_REPO:
        api.create_repo(OUT_REPO, private=True, exist_ok=True); assert api.repo_info(OUT_REPO).private, 'adapter repo is not private'
        api.upload_folder(folder_path='/workspace/adapter', repo_id=OUT_REPO, commit_message=f'LoRA {BASE} on {TRAIN}'); log('PUSHED adapter to', OUT_REPO)
    model = model.merge_and_unload(); adir = '/workspace/adapter'
elif ADAPTER:
    from peft import PeftModel
    adir = snapshot_download(ADAPTER, token=TOK, local_dir='/workspace/adapter')
    model = PeftModel.from_pretrained(base, adir).merge_and_unload()
else:
    raise SystemExit('need TRAIN or ADAPTER')
hw = load_file(f'{adir}/score_head.safetensors')['weight']
model.score = torch.nn.Linear(hw.shape[1], 1, bias=False); model.score.weight.data = hw.float()
model = model.to(dev).eval(); backbone, head = model.model, model.score
NO_MASK_NOW = NO_MASK
log('scoring model ready (LoRA merged into bf16, fp32 head)', 'NO_MASK', NO_MASK, {n: str(p.dtype) for n, p in [('embed', backbone.embed_tokens.weight), ('head', head.weight)]})
if CHECK:
    v = load_split(TRAIN_REPO, CHECK, 'val'); tv = time.time(); s = score_tk(backbone, head, tokenize(v))
    log('CHECK merged-model val', CHECK, auc_ll(v['label'].to_numpy(), s), f'{v.height / (time.time() - tv):,.0f} pairs/s')
if INPUTS:
    have = set(api.list_repo_files(IO, repo_type='dataset'))
for INP in INPUTS:
    stem = os.path.basename(INP).removesuffix('.parquet'); df = pl.read_parquet(hf_hub_download(IO, INP, repo_type='dataset', token=TOK))
    df = df.with_row_index('_i').filter(pl.col('_i') % NSHARD == SHARD).drop('_i'); log(INP, 'shard', f'{SHARD}/{NSHARD}', 'rows', df.height)
    for k, a in enumerate(range(0, df.height, PART)):
        dest = f'{OUT_DIR}/{stem}/s{SHARD}of{NSHARD}p{k}.parquet'
        if dest in have: log('skip (on hub)', dest); continue
        part = df.slice(a, PART); t = time.time(); tk = tokenize(part); tt = time.time() - t; s = score_tk(backbone, head, tk); ts = time.time() - t - tt
        part.select('s1_id', 'cand_id').with_columns(pl.Series('llm_logit', s)).write_parquet('/workspace/out.parquet')
        api.upload_file(path_or_fileobj='/workspace/out.parquet', path_in_repo=dest, repo_id=IO, repo_type='dataset')
        log(f'SCORED {dest}: {part.height:,} pairs, tokenize {tt:.0f}s, GPU scoring {part.height / ts:,.0f} pairs/s '
            f'(mean {tk[2].mean():.1f} tokens), logit mean {s.mean():.3f} share>0 {(s > 0).mean():.4f}')
log('ALL_DONE')
