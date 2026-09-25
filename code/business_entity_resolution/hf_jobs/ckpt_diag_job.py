"""HF Job (a100-large): encoder-variant diagnostic, in-domain (US/India embed_eval set) vs out-of-domain (French
synthetic bench). Variants: zs (stock e5-large), wise25 / wise50 (weight averages zs*(1-a) + ft_final*a), half (fine-tune
checkpoint at 50%, cb5af92b86), final (af8ae18). Full text only ("name | address", prompt 'query: ', max 80 tokens).
Metrics: US/India recall@1/5/20 of true pairs (query S1 -> own country pool); France: record->S1 top-1 accuracy of true
copies over all 259k France S1, S1->record recall@30 of true copies in the synthetic pool, and separation
P(cos(S1, true copy) > cos(S1, its lookalike))."""
import os, json, time, copy, numpy as np, polars as pl, torch
from huggingface_hub import snapshot_download, hf_hub_download, HfApi
TOK = os.environ['HF_TOKEN']; REPO = 'Arushhh/amlc-work'; W = '/workspace/cd'; T0 = time.time()
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:5.0f}s]', *a, flush=True)
snapshot_download(REPO, repo_type='dataset', local_dir=f'{W}/in', allow_patterns=['eval/embed_eval_set.parquet', 'norm/t1.parquet', 'frsyn/norm/*', 'frsyn/map.parquet'], token=TOK)
ev = pl.read_parquet(f'{W}/in/eval/embed_eval_set.parquet', columns=['entity_id', 'role', 'match_of', 'eval_country', 'text_full'])
t1 = pl.read_parquet(f'{W}/in/norm/t1.parquet', columns=['entity_id', 'country', 'raw_name', 'raw_address']).filter(pl.col('country') == 'france')
sy = pl.concat([pl.read_parquet(f'{W}/in/frsyn/norm/sy{s}.parquet', columns=['entity_id', 'raw_name', 'raw_address']) for s in ('2', '3')])
mp = pl.read_parquet(f'{W}/in/frsyn/map.parquet')
def full(df): return [(n or '').strip() + (' | ' + (a or '').strip() if (a or '').strip() else '') for n, a in zip(df['raw_name'].to_list(), df['raw_address'].to_list())]
T_ev, T_s1, T_sy = ev['text_full'].to_list(), full(t1), full(sy)
log('texts', len(T_ev), len(T_s1), len(T_sy))
from sentence_transformers import SentenceTransformer
p_half = snapshot_download('Arushhh/amlc-e5-ft', revision='halfway', token=TOK, local_dir=f'{W}/m_half')
p_final = snapshot_download('Arushhh/amlc-e5-ft', revision='af8ae184cce6e6cad37d8ad5ef53d158c9c84b96', token=TOK, local_dir=f'{W}/m_final')
zs = SentenceTransformer('intfloat/multilingual-e5-large', device='cuda'); ft = SentenceTransformer(p_final, device='cuda')
sd_zs = {k: v.detach().clone() for k, v in zs.state_dict().items()}; sd_ft = ft.state_dict()
def wise(a):
    m = copy.deepcopy(zs); sd = m.state_dict()
    for k in sd:
        if sd[k].is_floating_point(): sd[k].copy_((1 - a) * sd_zs[k] + a * sd_ft[k])
    return m
variants = [('zs', lambda: zs), ('wise25', lambda: wise(0.25)), ('wise50', lambda: wise(0.5)),
            ('half', lambda: SentenceTransformer(p_half, device='cuda')), ('final', lambda: ft)]
def enc(m, T):
    m.max_seq_length = 80
    return torch.from_numpy(m.encode(T, batch_size=512, prompt='query: ', normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float16)).cuda()
ids_ev = ev['entity_id'].to_list(); role = ev['role'].to_list(); mof = ev['match_of'].to_list(); ctry = ev['eval_country'].to_list()
s1_ids = t1['entity_id'].to_list(); s1_idx = {x: i for i, x in enumerate(s1_ids)}
sy_ids = sy['entity_id'].to_list(); sy_idx = {x: i for i, x in enumerate(sy_ids)}
mpd = {r['new_id']: r for r in mp.iter_rows(named=True)}
res = {}
for name, mk in variants:
    m = mk().half().eval(); E = enc(m, T_ev); S = enc(m, T_s1); Y = enc(m, T_sy); out = {}
    for c in ('US', 'India'):
        q = [i for i in range(len(ids_ev)) if role[i] == 'query' and ctry[i] == c]; qset = {ids_ev[i]: k for k, i in enumerate(q)}
        pool = [i for i in range(len(ids_ev)) if role[i] != 'query' and ctry[i] == c]
        sims = E[q] @ E[pool].T; top = sims.topk(20, dim=1).indices.cpu().numpy()
        hit = {1: 0, 5: 0, 20: 0}; n = 0
        pos = {ids_ev[pool[j]]: j for j in range(len(pool))}
        for j, i in enumerate(pool):
            if role[i] == 'match' and mof[i] in qset:
                n += 1; r = qset[mof[i]]; row = list(top[r])
                for k in hit: hit[k] += j in row[:k]
        out[c] = {f'R@{k}': round(v / n, 4) for k, v in hit.items()}
        del sims
    tr = mp.filter(pl.col('decoy_type') == 'true')
    yi = torch.tensor([sy_idx[x] for x in tr['new_id'].to_list()]).cuda(); si = torch.tensor([s1_idx[x] for x in tr['true_source1_entity_id'].to_list()]).cuda()
    acc = 0
    for b in range(0, len(yi), 8192):
        sc = Y[yi[b:b+8192]] @ S.T; acc += (sc.argmax(1) == si[b:b+8192]).sum().item()
    out['FR_rec2s1_top1'] = round(acc / len(yi), 4)
    s1s = sorted(set(tr['true_source1_entity_id'].to_list())); srow = torch.tensor([s1_idx[x] for x in s1s]).cuda()
    top30 = torch.cat([(S[srow[b:b+4096]] @ Y.T).topk(30, dim=1).indices for b in range(0, len(srow), 4096)]).cpu().numpy()
    pos_s1 = {x: k for k, x in enumerate(s1s)}; found = 0
    for rid, s in zip(tr['new_id'].to_list(), tr['true_source1_entity_id'].to_list()):
        found += sy_idx[rid] in set(top30[pos_s1[s]])
    out['FR_s1_rec_R@30'] = round(found / tr.height, 4)
    lk = mp.filter(pl.col('decoy_type') != 'true')
    tcos = {}
    ti = torch.tensor([sy_idx[x] for x in tr['new_id'].to_list()]).cuda(); ts = torch.tensor([s1_idx[x] for x in tr['true_source1_entity_id'].to_list()]).cuda()
    tc = (Y[ti].float() * S[ts].float()).sum(1).cpu().numpy()
    for s, v in zip(tr['true_source1_entity_id'].to_list(), tc): tcos.setdefault(s, []).append(v)
    li = torch.tensor([sy_idx[x] for x in lk['new_id'].to_list()]).cuda(); ls = torch.tensor([s1_idx[x] for x in lk['lookalike_of_source1_entity_id'].to_list()]).cuda()
    lc = (Y[li].float() * S[ls].float()).sum(1).cpu().numpy()
    win = tot = 0
    by = {}
    for s, v, dt in zip(lk['lookalike_of_source1_entity_id'].to_list(), lc, lk['decoy_type'].to_list()):
        for t in tcos.get(s, []):
            w = (t > v) + 0.5 * (t == v); win += w; tot += 1; b = by.setdefault(dt, [0, 0]); b[0] += w; b[1] += 1
    out['FR_sep_true_gt_lookalike'] = round(win / tot, 4); out['FR_sep_by_type'] = {k: round(a / b, 4) for k, (a, b) in by.items()}
    res[name] = out; log(name, json.dumps(out))
    del E, S, Y; torch.cuda.empty_cache()
open(f'{W}/ckpt_diag.json', 'w').write(json.dumps(res, indent=1))
HfApi(token=TOK).upload_file(path_or_fileobj=f'{W}/ckpt_diag.json', path_in_repo='frsyn/ckpt_diag.json', repo_id=REPO, repo_type='dataset')
log('CKPT_DIAG_DONE')
