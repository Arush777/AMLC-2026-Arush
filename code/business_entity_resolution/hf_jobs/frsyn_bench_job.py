"""HF Job (a100-large): French synthetic bench (evaluation only; Anupam's synthetic_france set, re-ID'd S2-99…/S3-99…).
For each encoder (zs = intfloat/multilingual-e5-large, ft = Arushhh/amlc-e5-ft@af8ae18) and each protocol
(syn = pool is the synthetic records only, as in Anupam's check; mix = synthetic records added to the real test France
S2/S3 pool): encode the synthetic records (same texts/prompt/lengths as encode_e5*.py), build France-only tables
t1/t2/t3, run scripts/dense_retrieval.py (--split test), upload frsyn/out/cands_{enc}_{proto}.parquet."""
import os, sys, time, subprocess, numpy as np, polars as pl, pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import snapshot_download, HfApi
TOK = os.environ['HF_TOKEN']; REPO = 'Arushhh/amlc-work'; W = '/workspace/fr'; T0 = time.time()
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:5.0f}s]', *a, flush=True)
ENC = {'zs': ('intfloat/multilingual-e5-large', None), 'ft': ('Arushhh/amlc-e5-ft', 'af8ae184cce6e6cad37d8ad5ef53d158c9c84b96'),
       'w50': ('WISE', 0.5)}
DIRS = {'zs': 'emb', 'ft': 'emb_ft', 'w50': 'emb_w50'}
ENC = {k: v for k, v in ENC.items() if k in os.environ.get('ENCODERS', 'zs,ft').split(',')}
pats = ['frsyn/norm/*', 'code/scripts/dense_retrieval.py'] + [f'norm/{t}.parquet' for t in ('t1', 't2', 't3')] + \
       [f'{d}/e5_{v}/{t}{e}' for d in sorted({'emb'} | {DIRS[k] for k in ENC}) for v in ('full', 'name') for t in ('t1', 't2', 't3') for e in ('.npy', '_ids.parquet')]
snapshot_download(REPO, repo_type='dataset', local_dir=f'{W}/in', allow_patterns=pats, token=TOK, max_workers=16); log('downloaded')
syn = {s: pl.read_parquet(f'{W}/in/frsyn/norm/sy{s}.parquet', columns=['entity_id', 'country', 'raw_name', 'raw_address']) for s in ('2', '3')}
def texts(df, variant):
    out = []
    for n, a in zip(df['raw_name'].to_list(), df['raw_address'].to_list()):
        n = (n or '').strip(); a = (a or '').strip()
        out.append(n if variant == 'name' or not a else n + ' | ' + a)
    return out
import torch
from sentence_transformers import SentenceTransformer
synvec = {}
for enc, (mid, rev) in ENC.items():
    if mid == 'WISE':  # (1-a)*stock + a*final fine-tune, same recipe as encode_e5_ft.py WISE_ALPHA
        pf = snapshot_download('Arushhh/amlc-e5-ft', revision='af8ae184cce6e6cad37d8ad5ef53d158c9c84b96', token=TOK, local_dir=f'{W}/m_ftw')
        m = SentenceTransformer('intfloat/multilingual-e5-large', device='cuda', model_kwargs={'torch_dtype': torch.float32})
        f32 = SentenceTransformer(pf, device='cuda', model_kwargs={'torch_dtype': torch.float32}); sb, sf = m.state_dict(), f32.state_dict()
        with torch.no_grad():
            for k, v in m.state_dict().items():
                if v.is_floating_point(): v.copy_((1 - rev) * sb[k] + rev * sf[k])
        m = m.half(); del f32
    else:
        path = mid if rev is None else snapshot_download(mid, revision=rev, token=TOK, local_dir=f'{W}/m_{enc}')
        m = SentenceTransformer(path, device='cuda', model_kwargs={'torch_dtype': torch.float16})
    m.eval()
    for v, L in (('full', 80), ('name', 32)):
        m.max_seq_length = L
        for s in ('2', '3'):
            e = m.encode(texts(syn[s], v), batch_size=512, prompt='query: ', normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            synvec[(enc, v, s)] = e.astype(np.float16)
    log('encoded synthetic with', enc, {k: v.shape for k, v in synvec.items() if k[0] == enc})
    del m; torch.cuda.empty_cache()
# France rows of the real tables, in embedding order
fr = {}
for t in ('t1', 't2', 't3'):
    ids = pq.read_table(f'{W}/in/emb/e5_full/{t}_ids.parquet').column('entity_id').to_pylist()
    ctry = pl.read_parquet(f'{W}/in/norm/{t}.parquet', columns=['entity_id', 'country'])
    cmap = dict(zip(ctry['entity_id'].to_list(), ctry['country'].to_list()))
    fr[t] = np.array([i for i, x in enumerate(ids) if cmap.get(x) == 'france'], dtype=np.int64)
    fr[t + '_ids'] = [ids[i] for i in fr[t]]
    log(t, 'france rows', len(fr[t]))
for enc in ENC:
    d = DIRS[enc]
    for t in ('t1', 't2', 't3'):  # the ft arrays must be in the same row order as the zs arrays
        assert pq.read_table(f'{W}/in/{d}/e5_full/{t}_ids.parquet').column('entity_id').to_pylist() == pq.read_table(f'{W}/in/emb/e5_full/{t}_ids.parquet').column('entity_id').to_pylist(), (enc, t)
    for proto in ('syn', 'mix'):
        H = f'{W}/hub_{enc}_{proto}'
        for v in ('full', 'name'):
            os.makedirs(f'{H}/emb/e5_{v}', exist_ok=True)
            for t in ('t1', 't2', 't3'):
                parts, idl = [], []
                if t == 't1' or proto == 'mix':
                    a = np.load(f'{W}/in/{d}/e5_{v}/{t}.npy', mmap_mode='r'); parts.append(np.asarray(a[fr[t]])); idl += fr[t + '_ids']
                if t != 't1':
                    s = t[1]; parts.append(synvec[(enc, v, s)]); idl += syn[s]['entity_id'].to_list()
                np.save(f'{H}/emb/e5_{v}/{t}.npy', np.concatenate(parts).astype(np.float16))
                pq.write_table(pa.table({'entity_id': idl}), f'{H}/emb/e5_{v}/{t}_ids.parquet')
        os.makedirs(f'{H}/norm', exist_ok=True)
        for t in ('t1', 't2', 't3'):
            ids = pq.read_table(f'{H}/emb/e5_full/{t}_ids.parquet').column('entity_id').to_pylist()
            pl.DataFrame({'entity_id': ids, 'country': ['france'] * len(ids)}).write_parquet(f'{H}/norm/{t}.parquet')
        O = f'{W}/out_{enc}_{proto}'
        r = subprocess.run([sys.executable, f'{W}/in/code/scripts/dense_retrieval.py', '--split', 'test', '--hub', H, '--out-dir', O, '--no-gt', '--s3', ''], capture_output=True, text=True)
        log(f'retrieval {enc}/{proto} exit {r.returncode}'); print('\n'.join((r.stdout + r.stderr).splitlines()[-12:]), flush=True)
        if r.returncode != 0: raise SystemExit(1)
        HfApi(token=TOK).upload_file(path_or_fileobj=f'{O}/test_cands.parquet', path_in_repo=f'frsyn/out/cands_{enc}_{proto}.parquet', repo_id=REPO, repo_type='dataset')
        log('uploaded', enc, proto)
log('FRSYN_BENCH_DONE')
