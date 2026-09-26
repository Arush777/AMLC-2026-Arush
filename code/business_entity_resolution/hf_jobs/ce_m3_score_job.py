"""HF Job (a100-large): score pair files of Arushhh/amlc-work with a fine-tuned cross-encoder. Copy of ce_score_job.py
with full hub paths: INPUTS = comma-separated paths in the dataset (e.g. ce/score_test_part0.parquet,
exp26/ce_m3/score_test_fr_w50.parquet), each written to OUT_DIR/<basename> (s1_id, cand_id, ce_logit).
Env: INPUTS, CE_REPO (default Arushhh/amlc-ce-m3), OUT_DIR (default exp26/ce_m3/scores), BS (1024), MAXLEN (128)."""
import os, time, numpy as np, polars as pl, torch
from huggingface_hub import hf_hub_download, snapshot_download, HfApi
from transformers import AutoTokenizer, AutoModelForSequenceClassification
TOK = os.environ['HF_TOKEN']; REPO = 'Arushhh/amlc-work'; INPUTS = os.environ['INPUTS'].split(','); T0 = time.time()
OUT_DIR = os.environ.get('OUT_DIR', 'exp26/ce_m3/scores').rstrip('/'); BS = int(os.environ.get('BS', 1024)); MAXLEN = int(os.environ.get('MAXLEN', 128))
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:5.0f}s]', *a, flush=True)
p = snapshot_download(os.environ.get('CE_REPO', 'Arushhh/amlc-ce-m3'), token=TOK, local_dir='/workspace/ce')
tok = AutoTokenizer.from_pretrained(p); model = AutoModelForSequenceClassification.from_pretrained(p).cuda().eval()
log('model loaded', os.environ.get('CE_REPO', 'Arushhh/amlc-ce-m3'), torch.cuda.get_device_name(0))
api = HfApi(token=TOK)
for INP in INPUTS:
    df = pl.read_parquet(hf_hub_download(REPO, INP, repo_type='dataset', token=TOK)); log(INP, 'pairs', df.height)
    order = np.argsort((df['text_a'].str.len_chars() + df['text_b'].str.len_chars()).to_numpy()); A, B = df['text_a'].to_list(), df['text_b'].to_list()
    out = np.zeros(df.height, dtype=np.float32); t = time.time()
    with torch.no_grad():
        for i in range(0, len(order), BS):
            j = order[i:i + BS]
            enc = tok([A[k] for k in j], [B[k] for k in j], truncation='longest_first', max_length=MAXLEN, padding=True, return_tensors='pt')
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out[j] = model(**{k: v.cuda() for k, v in enc.items()}).logits.float().squeeze(-1).cpu().numpy()
            if (i // BS) % 500 == 0: log(f'scored {i + len(j):,}/{df.height:,} ({(i + len(j)) / (time.time() - t):,.0f} pairs/s)')
    dest = f'{OUT_DIR}/{os.path.basename(INP)}'
    df.select('s1_id', 'cand_id').with_columns(pl.Series('ce_logit', out)).write_parquet('/workspace/out.parquet')
    api.upload_file(path_or_fileobj='/workspace/out.parquet', path_in_repo=dest, repo_id=REPO, repo_type='dataset')
    log('CE_SCORE_DONE', INP, '->', dest, f'{df.height / (time.time() - t):,.0f} pairs/s overall')
log('ALL_DONE')
