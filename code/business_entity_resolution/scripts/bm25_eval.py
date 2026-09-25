"""BM25 on the embed_eval pool (same 6,000 queries + 400 singletons per country, same 142k pool),
same 2-fold calibrated expected-F0.5 decision as embed_f05.py, plus ensembles with cached e5-large vectors."""
import os, sys, time, json, re, unicodedata
import numpy as np, pandas as pd, torch, duckdb, scipy.sparse as sp
sys.path.insert(0, '/opt/dlami/nvme/amlc/code')
from src.decode import best_subset
from src.metric import f05_entity
from sklearn.isotonic import IsotonicRegression
from sklearn.feature_extraction.text import CountVectorizer
BASE='/opt/dlami/nvme/amlc'; CACHE=f'{BASE}/embed_eval_cache'; SC=f'{BASE}/embed_f05_cache'
K=50; SEED=7; dev='cuda' if torch.cuda.is_available() else 'cpu'
def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)
ev=pd.read_parquet(f'{BASE}/parquet/embed_eval_set.parquet')
con=duckdb.connect(f'{BASE}/amlc.duckdb', read_only=True); con.execute("SET memory_limit='8GB'; SET threads=4")
sing=con.execute(f"""SELECT x.entity_id, x.business_name, x.business_address, x.country FROM gt g JOIN s1 x ON x.entity_id=g.source1_entity_id
  WHERE g.matched_entity_ids='' AND x.country IN ('US','India') QUALIFY row_number() OVER (PARTITION BY x.country ORDER BY hash(x.entity_id||'sing{SEED}'))<=400""").df(); con.close()
sing['text_full']=np.where(sing.business_address.str.strip().str.len()>0, sing.business_name.str.strip()+' | '+sing.business_address.str.strip(), sing.business_name.str.strip())
sing['text_name']=sing.business_name.str.strip()
def norm_txt(s):
    s=unicodedata.normalize('NFKD',s); s=''.join(c for c in s if not unicodedata.combining(c)).lower(); return re.sub(r'[^a-z0-9ऀ-෿]+',' ',s).strip()
def bm25_topk(docs, queries, analyzer='word', ngram=(1,1), k1=1.5, b=0.75):
    cv=CountVectorizer(analyzer=analyzer, ngram_range=ngram, dtype=np.float32, token_pattern=r'(?u)\b\w+\b' if analyzer=='word' else None)
    D=cv.fit_transform(docs).tocsr(); Q=cv.transform(queries).tocsr()
    N=D.shape[0]; df=np.asarray((D>0).sum(0)).ravel(); idf=np.log((N-df+0.5)/(df+0.5)+1.0).astype(np.float32)
    dl=np.asarray(D.sum(1)).ravel(); avgdl=dl.mean()
    D=D.tocoo(); denom=D.data+k1*(1-b+b*dl[D.row]/avgdl); W=sp.csr_matrix(((D.data*(k1+1)/denom)*idf[D.col], (D.row,D.col)), shape=D.shape)
    Qb=Q.copy(); Qb.data[:]=1.0   # binary query terms (standard BM25 query side)
    vals=[];idx=[]
    for s in range(0,Qb.shape[0],500):
        S=(Qb[s:s+500]@W.T).toarray(); i=np.argpartition(-S,K,axis=1)[:,:K]; v=np.take_along_axis(S,i,axis=1); o=np.argsort(-v,axis=1)
        vals.append(np.take_along_axis(v,o,axis=1)); idx.append(np.take_along_axis(i,o,axis=1))
    return np.vstack(vals).astype(np.float32), np.vstack(idx)
def topk_dense(Q,P,k):
    Qt=torch.from_numpy(np.asarray(Q,dtype=np.float32)).to(dev); Pt=torch.from_numpy(np.asarray(P,dtype=np.float32)).to(dev); vals=[];idx=[]
    for s in range(0,Qt.shape[0],512):
        v,i=torch.topk(Qt[s:s+512]@Pt.T,k,dim=1); vals.append(v.cpu().numpy()); idx.append(i.cpu().numpy())
    return np.vstack(vals), np.vstack(idx)
def retrieval(all_q, truth, pool_ids, idx, nq_matched):
    out={}
    for kk in (5,20,50):
        out[f'R@{kk}']=float(np.mean([len(set(pool_ids[idx[r][:kk]])&truth[all_q[r]])/len(truth[all_q[r]]) for r in range(nq_matched) if truth[all_q[r]]]))
    hit=[];rr=[]
    for r in range(nq_matched):
        ranks=[j for j in range(K) if pool_ids[idx[r][j]] in truth[all_q[r]]]
        hit.append(1.0 if ranks and ranks[0]==0 else 0.0); rr.append(1.0/(ranks[0]+1) if ranks else 0.0)
    out['Hit@1']=float(np.mean(hit)); out['MRR']=float(np.mean(rr)); return out
def decide_and_score(qids, truth, cand_ids, cand_sim, cand_lab):
    nq=len(qids); rng=np.random.default_rng(SEED); fold=rng.integers(0,2,nq); out={}
    for f in (0,1):
        tr=np.nonzero(fold!=f)[0]; te=np.nonzero(fold==f)[0]
        iso=IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(cand_sim[tr].ravel(), cand_lab[tr].ravel())
        prob=iso.predict(cand_sim[te].ravel()).reshape(len(te),K); chosen={}; claims={}
        for r,i in enumerate(te):
            p=prob[r]; order=np.argsort(-p); k,_=best_subset(p[order]); sel=[(cand_ids[i][order[j]], p[order[j]]) for j in range(k)]
            chosen[qids[i]]=sel
            for cid,pp in sel: claims.setdefault(cid,[]).append((pp,qids[i]))
        keep={cid:max(v)[1] for cid,v in claims.items()}
        pred={q:{cid for cid,pp in sel if keep[cid]==q} for q,sel in chosen.items()}
        sc=[f05_entity(pred[qids[i]], truth[qids[i]]) for i in te]; is_s=np.array([len(truth[qids[i]])==0 for i in te])
        out[f]=dict(macro_f05=float(np.mean(sc)), f05_nonsingleton=float(np.mean(np.array(sc)[~is_s])), singleton_empty=float(np.mean([len(pred[qids[i]])==0 for i in te if len(truth[qids[i]])==0])),
                    precision=float(np.mean([len(pred[qids[i]]&truth[qids[i]])/len(pred[qids[i]]) for i in te if pred[qids[i]]])), recall=float(np.mean([len(pred[qids[i]]&truth[qids[i]])/len(truth[qids[i]]) for i in te if truth[qids[i]]])))
    return {k:(out[0][k]+out[1][k])/2 for k in out[0]}
results=[]
for c in ['US','India']:
    in_c=(ev.eval_country==c).to_numpy(); isq=(ev.role=='query').to_numpy(); qrows=np.nonzero(in_c&isq)[0]; prows=np.nonzero(in_c&~isq)[0]
    qids=ev.entity_id.to_numpy()[qrows].tolist(); pool_ids=ev.entity_id.to_numpy()[prows]; pool_mo=ev.match_of.to_numpy()[prows]
    srows=np.nonzero((sing.country==c).to_numpy())[0]; sids=sing.entity_id.to_numpy()[srows].tolist(); all_q=qids+sids; truth={q:set() for q in all_q}
    for pid,mo in zip(pool_ids,pool_mo):
        if mo is not None and mo in truth: truth[mo].add(pid)
    docs=[norm_txt(t) for t in ev.text_full.to_numpy()[prows]]; qs=[norm_txt(t) for t in ev.text_full.to_numpy()[qrows]]+[norm_txt(t) for t in sing.text_full.to_numpy()[srows]]
    docs_n=[norm_txt(t) for t in ev.text_name.to_numpy()[prows]]; qs_n=[norm_txt(t) for t in ev.business_name.to_numpy()[qrows]]+[norm_txt(t) for t in sing.text_name.to_numpy()[srows]]
    sims={}
    t=time.time(); sims['bm25-word']=bm25_topk(docs,qs,'word',(1,1)); log(f"{c} bm25-word {time.time()-t:.0f}s")
    t=time.time(); sims['bm25-word12']=bm25_topk(docs,qs,'word',(1,2)); log(f"{c} bm25-word+bigram {time.time()-t:.0f}s")
    t=time.time(); sims['bm25-char3']=bm25_topk(docs,qs,'char',(3,3)); log(f"{c} bm25-char3 {time.time()-t:.0f}s")
    t=time.time(); sims['bm25-word[name]']=bm25_topk(docs_n,qs_n,'word',(1,1)); log(f"{c} bm25-word name-only {time.time()-t:.0f}s")
    E=np.load(f'{CACHE}/e5-large__full.npy', mmap_mode='r'); Es=np.load(f'{SC}/e5-large__sing.npy')[srows]
    sims['e5-large']=topk_dense(np.vstack([np.asarray(E[qrows]),Es]), np.asarray(E[prows]), K)
    def zs(v): return (v-v.mean())/(v.std()+1e-9)
    Z={kk:zs(sims[kk][0]) for kk in sims}
    def ensemble(keys):
        out_v=[];out_i=[]
        for r in range(len(all_q)):
            d={}
            for kk in keys:
                z=Z[kk][r]; ids=sims[kk][1][r]
                for j in range(K): d.setdefault(ids[j],{})[kk]=z[j]
            rows=sorted([(sum(dd.get(kk, Z[kk][r].min()) for kk in keys)/len(keys), pid) for pid,dd in d.items()], reverse=True)[:K]
            out_v.append([x for x,_ in rows]+[-9.0]*(K-len(rows))); out_i.append([p for _,p in rows]+[rows[-1][1]]*(K-len(rows)))
        return np.array(out_v,dtype=np.float32), np.array(out_i)
    sims['ens:e5+bm25-word']=ensemble(['e5-large','bm25-word']); sims['ens:e5+bm25-char3']=ensemble(['e5-large','bm25-char3'])
    for key,(v,i) in sims.items():
        cand_ids=pool_ids[i]; lab=np.array([[1.0 if cid in truth[all_q[r]] else 0.0 for cid in cand_ids[r]] for r in range(len(all_q))],dtype=np.float32)
        r=retrieval(all_q,truth,pool_ids,i,len(qids)); r.update(decide_and_score(all_q,truth,cand_ids,v.astype(np.float32),lab)); r['country']=c; r['model']=key; results.append(r)
        log(f"  {c:5s} {key:20s} R@5={r['R@5']:.3f} R@20={r['R@20']:.3f} R@50={r['R@50']:.3f} Hit@1={r['Hit@1']:.3f} MRR={r['MRR']:.3f} | macroF0.5={r['macro_f05']:.4f} P={r['precision']:.3f} R={r['recall']:.3f} sing={r['singleton_empty']:.3f}")
df=pd.DataFrame(results)[['country','model','R@5','R@20','R@50','Hit@1','MRR','macro_f05','f05_nonsingleton','singleton_empty','precision','recall']]
pd.set_option('display.width',250); print("\n=== BM25 vs e5 on the same pool ==="); print(df.round(4).to_string(index=False))
df.to_csv(f'{BASE}/bm25_eval_results.csv', index=False); log("DONE")
