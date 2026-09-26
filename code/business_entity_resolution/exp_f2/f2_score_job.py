"""HF Job (a100-large), exp26/f2: score pair files (s1_id, cand_id, text_a, text_b) with a cross-encoder repo.
Scoring code is the scoring part of exp26/transplant tp_ce_job.py (bf16 autocast, length-sorted batches of 1024,
MAXLEN 128, truncation longest_first). Env: CE_REPO (model repo), SCORE (comma list repo:path), SCORE_DEST (repo:dir);
output <dir>/<basename> with s1_id, cand_id, ce_logit."""
import os, time, numpy as np, polars as pl, torch
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
from transformers import AutoTokenizer, AutoModelForSequenceClassification
TOK = os.environ['HF_TOKEN']; T0 = time.time(); MAXLEN = int(os.environ.get('MAXLEN', 128))
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:5.0f}s]', *a, flush=True)
def get(spec):
    repo, path = spec.split(':', 1)
    return pl.read_parquet(hf_hub_download(repo, path, repo_type='dataset', token=TOK))
p = snapshot_download(os.environ['CE_REPO'], token=TOK, local_dir='/workspace/ce')
tok = AutoTokenizer.from_pretrained(p); model = AutoModelForSequenceClassification.from_pretrained(p, num_labels=1).cuda().eval()
log('model', os.environ['CE_REPO'], torch.cuda.get_device_name(0))
pool = ThreadPoolExecutor(4)
def enc(A, B, j):
    return tok([A[k] for k in j], [B[k] for k in j], truncation='longest_first', max_length=MAXLEN, padding=True, return_tensors='pt')
@torch.no_grad()
def score(df, bs=1024, every=500, tag=''):
    order = np.argsort((df['text_a'].str.len_chars() + df['text_b'].str.len_chars()).to_numpy())
    A, B = df['text_a'].to_list(), df['text_b'].to_list(); chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    out = np.zeros(df.height, dtype=np.float32); futs = [pool.submit(enc, A, B, chunks[i]) for i in range(min(8, len(chunks)))]; t = time.time()
    for n, j in enumerate(chunks):
        e = futs[n].result(); futs[n] = None
        if n + 8 < len(chunks): futs.append(pool.submit(enc, A, B, chunks[n + 8]))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out[j] = model(**{k: v.cuda(non_blocking=True) for k, v in e.items()}).logits.float().squeeze(-1).cpu().numpy()
        if every and n % every == 0: log(f'  {tag} scored {min((n + 1) * bs, df.height):,}/{df.height:,} ({min((n + 1) * bs, df.height) / (time.time() - t):,.0f} pairs/s)')
    return out
api = HfApi(token=TOK); drepo, ddir = os.environ['SCORE_DEST'].split(':', 1)
for spec in (x for x in os.environ['SCORE'].split(',') if x):
    df = get(spec); log('scoring', spec, df.height); t = time.time()
    s = score(df, tag=os.path.basename(spec))
    assert np.isfinite(s).all(), 'non-finite logits'
    df.select('s1_id', 'cand_id').with_columns(pl.Series('ce_logit', s)).write_parquet('/workspace/out.parquet')
    name = os.path.basename(spec.split(':', 1)[1])
    api.upload_file(path_or_fileobj='/workspace/out.parquet', path_in_repo=f'{ddir}/{name}', repo_id=drepo, repo_type='dataset')
    log('SCORED', spec, '->', f'{ddir}/{name}', f'{df.height / (time.time() - t):,.0f} pairs/s')
log('F2_SCORE_DONE')
