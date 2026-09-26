"""GPU worker job (exp26/q35, T2): Qwen/Qwen3.5-4B LLM cross-encoder with warm-start training.
Model code = code/q35_ce_job.py unchanged (text tower `model.model.language_model` of the multimodal wrapper, LoRA targets
incl. the Gated-DeltaNet projections in_proj_qkv/z/a/b + out_proj, PADMULT right padding, NO_MASK scoring, transformers
5.17 API). Training features = code/fr_llm_job.py (Arushhh/xw-frllm):
  WARM=<adapter repo>   continue that LoRA adapter + score head as TRAINABLE (PeftModel.from_pretrained(is_trainable=True),
                        score_head.safetensors copied into the head, llm_ce_meta.json base/maxlen asserted). Without WARM,
                        TRAIN starts a fresh LoRA exactly as q35_ce_job.py.
  TRAIN=<path in TRAIN_REPO>  EPOCHS on split=='train' (all rows if the file has no split column), first N_TRAIN rows if
                        set. LR 1e-4, or 5e-5 when WARM is set; every other hyper-parameter as q35_ce_job.py (BS 64,
                        MAXLEN 128, AdamW, 5% warmup + linear decay, grad clip 1.0, bucketed shuffle, seed 0).
  VAL=<path in TRAIN_REPO>  rows with a 'vset' column (split=='val' if present): AUC/logloss per vset + real_all (vsets
                        named real_*), BEFORE training (VAL_BEFORE=1) and after the last step. Reporting only, never used
                        for early stopping. Saved to WORK/val_{before,after}.parquet (+ IO VAL_OUT/ if VAL_OUT is set).
  GATE=<vset><op><thr>,...  optional pre-registered check on after-minus-before AUC, op '>' or '>=' (e.g.
                        'in_h1_true>0.001,real_us>=-0.0005'). The adapter is pushed either way; on failure the job logs
                        GATE_FAIL and stops before scoring INPUTS.
  OUT_REPO=<model repo> push adapter + score head, then llm_ce_meta.json last (repo created PRIVATE).
  ADAPTER=<repo>        score-only: load a trained adapter + head (as q35_ce_job.py). CHECK=<path in TRAIN_REPO> re-scores
                        its val split with the merged model.
  INPUTS=a.parquet,...  (paths in IN_REPO, or 'repo:path') scored exactly as q35_ce_job.py: rows i % NSHARD == SHARD, parts
                        of PART rows -> IO OUT_DIR/<stem>/s<SHARD>of<NSHARD>p<k>.parquet (s1_id, cand_id, llm_logit);
                        parts already on the Hub are skipped (restartable).
WORK = local scratch dir (default ~/amlc_ws/w_<RUN>), so jobs on two GPUs never share files."""
import os, re, time, math, json, itertools, numpy as np, polars as pl, torch
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from safetensors.torch import save_file, load_file
E = os.environ.get
TOK = os.environ['HF_TOKEN']; IO = E('IO_REPO', 'Arushhh/xw-q35'); IN = E('IN_REPO', 'Arushhh/xw-q4d'); BASE = E('BASE', 'Qwen/Qwen3.5-4B'); T0 = time.time()
WARM, TRAIN, TRAIN_REPO, VAL, N_TRAIN = E('WARM', ''), E('TRAIN', ''), E('TRAIN_REPO', IN), E('VAL', ''), int(E('N_TRAIN', 0))
VAL_BEFORE, VAL_OUT, GATE = E('VAL_BEFORE', '1') == '1', E('VAL_OUT', '').rstrip('/'), E('GATE', '')
ADAPTER, OUT_REPO, CHECK = E('ADAPTER', ''), E('OUT_REPO', ''), E('CHECK', '')
INPUTS = [x for x in E('INPUTS', '').split(',') if x]; OUT_DIR = E('OUT_DIR', '').rstrip('/')
SHARD, NSHARD, PART = int(E('SHARD', 0)), int(E('NSHARD', 1)), int(E('PART', 400_000))
LR = float(E('LR', 5e-5 if WARM else 1e-4))
BS, SBS, MAXLEN, EPOCHS = int(E('BS', 64)), int(E('SBS', 1024)), int(E('MAXLEN', 128)), float(E('EPOCHS', 1))
R, ALPHA, SEED, PADMULT = int(E('LORA_R', 16)), int(E('LORA_ALPHA', 32)), int(E('SEED', 0)), int(E('PADMULT', 16))
NO_MASK = E('NO_MASK', '0') == '1'
RUN = E('RUN', (OUT_REPO or ADAPTER or 'run').split('/')[-1]); WORK = E('WORK', os.path.expanduser(f'~/amlc_ws/w_{RUN}'))
os.makedirs(WORK, exist_ok=True)
GATES = {}
for g in [x.strip() for x in GATE.split(',') if x.strip()]:
    m = re.fullmatch(r'([\w.-]+)(>=|>)(-?[\d.]+(?:e-?\d+)?)', g); assert m, f'bad GATE item {g!r}'
    GATES[m.group(1)] = (m.group(2), float(m.group(3)))
assert not GATES or (TRAIN and VAL and VAL_BEFORE), 'GATE needs TRAIN, VAL and VAL_BEFORE=1'
torch.backends.cuda.matmul.allow_tf32 = True; torch.manual_seed(SEED)
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time() - T0:5.0f}s]', *a, flush=True)
api = HfApi(token=TOK); dev = 'cuda'
import transformers, peft
try:
    import fla; FLA = getattr(fla, '__version__', 'yes')
except Exception as e:  # noqa: BLE001
    FLA = f'MISSING ({type(e).__name__}: {e})'
log('config', dict(BASE=BASE, IO=IO, IN=IN, WARM=WARM, TRAIN=TRAIN, TRAIN_REPO=TRAIN_REPO, VAL=VAL, N_TRAIN=N_TRAIN, GATE=GATES, ADAPTER=ADAPTER,
    OUT_REPO=OUT_REPO, CHECK=CHECK, INPUTS=INPUTS, OUT_DIR=OUT_DIR, VAL_OUT=VAL_OUT, SHARD=SHARD, NSHARD=NSHARD, LR=LR, BS=BS, SBS=SBS,
    MAXLEN=MAXLEN, EPOCHS=EPOCHS, R=R, ALPHA=ALPHA, PADMULT=PADMULT, NO_MASK=NO_MASK, WORK=WORK), torch.cuda.get_device_name(0),
    os.cpu_count(), 'cpus', {'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__, 'fla': FLA})
if E('REQUIRE_FLA', '1') == '1' and FLA.startswith('MISSING'): raise SystemExit(f'fla required: {FLA}')
tok = AutoTokenizer.from_pretrained(BASE); PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
tpool = ThreadPoolExecutor(8); NO_MASK_NOW = False
def tokenize(df):
    A = ('A: ' + df['text_a'].fill_null('')).to_list(); B = ('\nB: ' + df['text_b'].fill_null('')).to_list(); C = 20000
    encs = list(tpool.map(lambda i: tok(A[i:i + C], B[i:i + C], truncation='longest_first', max_length=MAXLEN)['input_ids'],
                          range(0, len(A), C)))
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
def text_backbone(m):  # Qwen3_5ForSequenceClassification -> Qwen3_5Model -> language_model (Qwen3_5TextModel)
    return m.model.language_model if hasattr(m.model, 'language_model') else m.model
def fwd(backbone, head, ids, msk, last, use_mask=True):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        h = backbone(input_ids=ids, attention_mask=msk if use_mask else None, use_cache=False).last_hidden_state
    return head(h[torch.arange(h.shape[0], device=dev), last].float()).squeeze(-1)
@torch.no_grad()
def score_tk(backbone, head, tk, bs=None):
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
    y = np.asarray(y).astype(np.float64); p = 1 / (1 + np.exp(-s.astype(np.float64)))
    two = len(np.unique(y)) == 2
    return {'auc': round(float(roc_auc_score(y, s)), 5) if two else None,
            'logloss': round(float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])), 5),
            'acc@0': round(float(((s > 0) == (y > 0.5)).mean()), 5), 'pos_share@0': round(float((s > 0).mean()), 5),
            'label_pos': round(float(y.mean()), 5), 'n': int(len(y))}
def load_split(repo, path, split):
    df = pl.read_parquet(path if os.path.isfile(path) else hf_hub_download(repo, path, repo_type='dataset', token=TOK))  # gate copy: local files allowed
    if 'split' in df.columns: return df.filter(pl.col('split') == split)
    log(f'{path}: no split column, using all {df.height:,} rows as {split}'); return df
def put(path_local, path_in_repo):
    try: api.upload_file(path_or_fileobj=path_local, path_in_repo=path_in_repo, repo_id=IO, repo_type='dataset')
    except Exception as e: log('upload failed', path_in_repo, type(e).__name__, str(e)[:200])  # noqa: BLE001, E701
base, info = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                                output_loading_info=True)
miss = [k for k in info.get('missing_keys', []) if not k.startswith('score.')]
log('base loaded', type(base).__name__, BASE, f'{sum(p.numel() for p in base.parameters()) / 1e9:.3f}B params', 'missing', list(info.get('missing_keys', []))[:5],
    'unexpected', len(info.get('unexpected_keys', [])), 'mismatched', list(info.get('mismatched_keys', []))[:3])
assert not miss, f'backbone weights missing: {miss[:10]}'
base.config.pad_token_id = PAD; base.config.use_cache = False
try: base.config.get_text_config().use_cache = False
except Exception: pass  # noqa: E701
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'in_proj_a', 'in_proj_b', 'out_proj', 'gate_proj', 'up_proj', 'down_proj']
if TRAIN:
    from peft import LoraConfig, get_peft_model, PeftModel
    tr = load_split(TRAIN_REPO, TRAIN, 'train'); tr = tr.head(N_TRAIN) if N_TRAIN else tr
    val = load_split(TRAIN_REPO, VAL, 'val') if VAL else None
    def by(df, col):
        return df.group_by(col).agg(pl.len().alias('n'), pl.col('label').mean().round(4).alias('pos')).sort(col).to_dicts() if col in df.columns else None
    log('train pairs', tr.height, 'pos share', round(float(tr['label'].mean()), 4), 'by src', by(tr, 'src'), 'val', None if val is None else by(val, 'vset'))
    t = time.time(); tk_tr = tokenize(tr); tk_val = tokenize(val) if val is not None else None; y_tr = tr['label'].to_numpy().astype(np.float32)
    log(f'tokenized in {time.time() - t:.0f}s; train tokens/pair mean {tk_tr[2].mean():.1f} p99 {np.percentile(tk_tr[2], 99):.0f} max {tk_tr[2].max()}, '
        f'truncated share {(tk_tr[2] >= MAXLEN).mean():.4f}')
    wmeta = None
    if WARM:
        wdir = WARM if os.path.isdir(WARM) else snapshot_download(WARM, token=TOK, local_dir=f'{WORK}/warm'); wmeta = json.load(open(f'{wdir}/llm_ce_meta.json'))  # finetune copy: local WARM dir
        assert wmeta['maxlen'] == MAXLEN and wmeta['base'] == BASE, {k: wmeta.get(k) for k in ('base', 'maxlen')}
        model = PeftModel.from_pretrained(base, wdir, is_trainable=True).to(dev)
    else:
        cfg = LoraConfig(task_type='SEQ_CLS', r=R, lora_alpha=ALPHA, lora_dropout=0.05,
                         target_modules=r'.*language_model.*\.(' + '|'.join(TARGETS) + r')$', modules_to_save=['score'])
        model = get_peft_model(base, cfg).to(dev)
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    inner = model.base_model.model; backbone, head = text_backbone(inner), inner.score
    if WARM:
        hw = load_file(f'{wdir}/score_head.safetensors')['weight'].float().to(dev); hcur = head.modules_to_save['default'].weight
        log('warm start from', WARM, 'meta', {k: wmeta.get(k) for k in ('train', 'n_train', 'lr', 'bs', 'maxlen', 'r', 'alpha', 'padmult', 'val_final')},
            'head max|diff| adapter-vs-score_head', float((hcur.detach().float() - hw).abs().max()))
        with torch.no_grad(): hcur.copy_(hw)
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    nlora = sum(1 for n, p in model.named_parameters() if p.requires_grad and 'lora_' in n)
    nl = sorted({n.split('.lora_A')[0].rsplit('.', 1)[-1] for n, _ in model.named_parameters() if 'lora_A' in n})
    log(f'trainable params {ntr / 1e6:.2f}M in {nlora} LoRA tensors (+ head); LoRA on {nl}')
    assert nlora > 0 and ntr > 1e6
    vsets = val['vset'].cast(pl.Utf8).to_numpy() if val is not None else None; yv = val['label'].to_numpy() if val is not None else None
    def val_metrics(tag):
        model.eval(); tv = time.time(); s = score_tk(backbone, head, tk_val); model.train(); r = {}
        for k in sorted(set(vsets)): m = vsets == k; r[k] = auc_ll(yv[m], s[m])
        m = np.char.startswith(vsets.astype(str), 'real_')
        if m.any(): r['real_all'] = auc_ll(yv[m], s[m])
        log(f'VAL_{tag}', json.dumps(r), f'({len(yv) / (time.time() - tv):,.0f} pairs/s unmerged)')
        keep = [c for c in ('s1_id', 'cand_id') if c in val.columns]
        val.select(keep).with_columns(pl.Series('vset', vsets), pl.Series('label', yv), pl.Series('llm_logit', s)).write_parquet(f'{WORK}/val_{tag}.parquet')
        json.dump(r, open(f'{WORK}/val_{tag}.json', 'w'), indent=1)
        if VAL_OUT: put(f'{WORK}/val_{tag}.parquet', f'{VAL_OUT}/val_{tag}.parquet'); put(f'{WORK}/val_{tag}.json', f'{VAL_OUT}/val_{tag}.json')
        return r
    vm_before = val_metrics('before') if (val is not None and VAL_BEFORE) else None
    rng = np.random.default_rng(SEED); batches = []
    for ep in range(int(math.ceil(EPOCHS))):  # bucketed shuffle: sort by length inside mega-chunks of 64 batches (as production)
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
        if step < 3 or (step + 1) % 200 == 0:
            el = time.time() - t
            log(f'step {step + 1}/{steps} loss(sampled) {run_loss / 10:.4f} lr {sch.get_last_lr()[0]:.2e} train {seen / el:,.0f} pairs/s, '
                f'ETA {(steps - step - 1) * el / (step + 1) / 60:.1f} min'); run_loss = 0.0 if step >= 3 else run_loss
    bpool.shutdown(); train_s = time.time() - t
    log(f'TRAIN_DONE {steps} steps, {seen:,} pairs in {train_s:.0f}s = {seen / train_s:,.0f} pairs/s')
    vm = val_metrics('after') if val is not None else None
    gate_ok, gate = True, None
    if GATES:
        gate = {}
        for vs, (op, thr) in GATES.items():
            b, a = vm_before[vs]['auc'], vm[vs]['auc']; d = round(a - b, 5); ok = d > thr if op == '>' else d >= thr
            gate[vs] = {'before': b, 'after': a, 'delta': d, 'rule': f'{op}{thr}', 'pass': ok}; gate_ok = gate_ok and ok
        log('GATE_PASS' if gate_ok else 'GATE_FAIL', json.dumps(gate))
    adir = f'{WORK}/adapter'; os.makedirs(adir, exist_ok=True); model.save_pretrained(adir)
    save_file({'weight': head.modules_to_save['default'].weight.detach().float().cpu().contiguous()}, f'{adir}/score_head.safetensors')
    json.dump({'base': BASE, 'warm_start': WARM or None, 'warm_meta': wmeta, 'train': f'{TRAIN_REPO}/{TRAIN}', 'n_train': tr.height,
               'by_src': by(tr, 'src'), 'val': f'{TRAIN_REPO}/{VAL}' if VAL else None, 'lr': LR, 'bs': BS, 'maxlen': MAXLEN,
               'r': (wmeta or {}).get('r', R), 'alpha': (wmeta or {}).get('alpha', ALPHA), 'targets': TARGETS, 'padmult': PADMULT, 'epochs': EPOCHS,
               'val_before': vm_before, 'val_final': vm, 'gate': gate, 'train_pairs_per_s': seen / train_s, 'gpu': torch.cuda.get_device_name(0)},
              open(f'{adir}/llm_ce_meta.json', 'w'), indent=1)
    if OUT_REPO:
        api.create_repo(OUT_REPO, private=True, exist_ok=True); assert api.repo_info(OUT_REPO).private, 'adapter repo is not private'
        api.upload_folder(folder_path=adir, repo_id=OUT_REPO, ignore_patterns=['llm_ce_meta.json'],  # meta LAST: waiters poll for it
                          commit_message=f'Qwen3.5 {"warm " + WARM if WARM else "fresh LoRA"} on {TRAIN_REPO}/{TRAIN}')
        api.upload_file(path_or_fileobj=f'{adir}/llm_ce_meta.json', path_in_repo='llm_ce_meta.json', repo_id=OUT_REPO)
        log('PUSHED adapter to', OUT_REPO)
    if not gate_ok:
        log('stopping before scoring: pre-registered gate failed'); raise SystemExit(0)
    del opt; model = model.merge_and_unload(); torch.cuda.empty_cache()
elif ADAPTER:
    from peft import PeftModel
    adir = ADAPTER if os.path.isdir(ADAPTER) else snapshot_download(ADAPTER, token=TOK, local_dir=f'{WORK}/adapter')  # gate copy: local dir allowed
    model = PeftModel.from_pretrained(base, adir).merge_and_unload()
else:
    raise SystemExit('need TRAIN or ADAPTER')
hw = load_file(f'{adir}/score_head.safetensors')['weight']
model.score = torch.nn.Linear(hw.shape[1], 1, bias=False); model.score.weight.data = hw.float()
model = model.to(dev).eval(); backbone, head = text_backbone(model), model.score
NO_MASK_NOW = NO_MASK
log('scoring model ready (LoRA merged into bf16, fp32 head)', 'NO_MASK', NO_MASK, {n: str(p.dtype) for n, p in [('embed', backbone.embed_tokens.weight), ('head', head.weight)]})
if CHECK:
    v = load_split(TRAIN_REPO, CHECK, 'val'); tv = time.time(); s = score_tk(backbone, head, tokenize(v))
    log('CHECK merged-model val', CHECK, auc_ll(v['label'].to_numpy(), s), f'{v.height / (time.time() - tv):,.0f} pairs/s')
LOCAL_OUT = OUT_DIR.startswith('/')  # gate copy: local output, nothing uploaded
have = set()
if INPUTS and not LOCAL_OUT:
    api.create_repo(IO, repo_type='dataset', private=True, exist_ok=True); assert api.repo_info(IO, repo_type='dataset').private
    have = set(api.list_repo_files(IO, repo_type='dataset'))
for INP in INPUTS:
    src_repo, path = INP.split(':', 1) if ':' in INP else (IN, INP)
    stem = os.path.basename(path).removesuffix('.parquet'); df = pl.read_parquet(path if os.path.isfile(path) else hf_hub_download(src_repo, path, repo_type='dataset', token=TOK))  # finetune copy: local INPUTS
    df = df.with_row_index('_i').filter(pl.col('_i') % NSHARD == SHARD).drop('_i'); log(INP, 'shard', f'{SHARD}/{NSHARD}', 'rows', df.height)
    for k, a in enumerate(range(0, df.height, PART)):
        dest = f'{OUT_DIR}/{stem}/s{SHARD}of{NSHARD}p{k}.parquet'
        if dest in have or (LOCAL_OUT and os.path.exists(dest)): log('skip (exists)', dest); continue
        part = df.slice(a, PART); t = time.time(); tk = tokenize(part); tt = time.time() - t; s = score_tk(backbone, head, tk); ts = time.time() - t - tt
        part.select('s1_id', 'cand_id').with_columns(pl.Series('llm_logit', s)).write_parquet(f'{WORK}/out.parquet')
        if LOCAL_OUT: os.makedirs(os.path.dirname(dest), exist_ok=True); os.replace(f'{WORK}/out.parquet', dest)
        else: api.upload_file(path_or_fileobj=f'{WORK}/out.parquet', path_in_repo=dest, repo_id=IO, repo_type='dataset')
        log(f'SCORED {dest}: {part.height:,} pairs, tokenize {tt:.0f}s, GPU scoring {part.height / ts:,.0f} pairs/s '
            f'(mean {tk[2].mean():.1f} tokens), logit mean {s.mean():.3f} share>0 {(s > 0).mean():.4f}')
log('ALL_DONE')
