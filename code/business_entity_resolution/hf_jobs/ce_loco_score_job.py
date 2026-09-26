"""HF Job (a100-large): score pair files of Arushhh/amlc-work with a cross-encoder (exp26/ce_loco). Copy of
ce_score_job.py with full hub paths and tokenisation prefetched in background threads (the fast tokenizer releases
the GIL, so the GPU no longer waits on it). INPUTS = comma-separated dataset paths, each written to
OUT_DIR/<basename> (s1_id, cand_id, ce_logit). Env: INPUTS, CE_REPO, OUT_DIR, BS (1024), MAXLEN (128)."""
import os, time, numpy as np, polars as pl, torch
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
from transformers import AutoTokenizer, AutoModelForSequenceClassification
TOK = os.environ['HF_TOKEN']; REPO = 'Arushhh/amlc-work'; INPUTS = os.environ['INPUTS'].split(','); T0 = time.time()
CE = os.environ['CE_REPO']; OUT_DIR = os.environ['OUT_DIR'].rstrip('/'); BS = int(os.environ.get('BS', 1024)); MAXLEN = int(os.environ.get('MAXLEN', 128))
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:5.0f}s]', *a, flush=True)
p = snapshot_download(CE, token=TOK, local_dir='/workspace/ce')
tok = AutoTokenizer.from_pretrained(p); model = AutoModelForSequenceClassification.from_pretrained(p).cuda().eval()
log('model loaded', CE, torch.cuda.get_device_name(0))
api = HfApi(token=TOK); pool = ThreadPoolExecutor(4)
for INP in INPUTS:
    df = pl.read_parquet(hf_hub_download(REPO, INP, repo_type='dataset', token=TOK)); log(INP, 'pairs', df.height)
    order = np.argsort((df['text_a'].str.len_chars() + df['text_b'].str.len_chars()).to_numpy()); A, B = df['text_a'].to_list(), df['text_b'].to_list()
    chunks = [order[i:i + BS] for i in range(0, len(order), BS)]
    enc_of = lambda j: tok([A[k] for k in j], [B[k] for k in j], truncation='longest_first', max_length=MAXLEN, padding=True, return_tensors='pt')
    out = np.zeros(df.height, dtype=np.float32); t = time.time(); futs = [pool.submit(enc_of, chunks[i]) for i in range(min(8, len(chunks)))]
    with torch.no_grad():
        for n, j in enumerate(chunks):
            enc = futs[n].result(); futs[n] = None
            if n + 8 < len(chunks): futs.append(pool.submit(enc_of, chunks[n + 8]))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out[j] = model(**{k: v.cuda(non_blocking=True) for k, v in enc.items()}).logits.float().squeeze(-1).cpu().numpy()
            if n % 300 == 0: log(f'scored {min((n + 1) * BS, df.height):,}/{df.height:,} ({min((n + 1) * BS, df.height) / (time.time() - t):,.0f} pairs/s)')
    dest = f'{OUT_DIR}/{os.path.basename(INP)}'
    df.select('s1_id', 'cand_id').with_columns(pl.Series('ce_logit', out)).write_parquet('/workspace/out.parquet')
    api.upload_file(path_or_fileobj='/workspace/out.parquet', path_in_repo=dest, repo_id=REPO, repo_type='dataset')
    log('CE_SCORE_DONE', INP, '->', dest, f'{df.height / (time.time() - t):,.0f} pairs/s overall')
log('ALL_DONE')
