"""Estimate each file's macro F0.5 from per-pattern truth rates (judge) + per-entity pattern counts.
Truth model: each predicted pair of pattern P is true w.p. t[P] (independent); each entity also has Poisson(lam) true pairs no file found.
lam is fitted to one anchor (B=0.922 or C=0.955); the other anchor is then PREDICTED as a check."""
import json, sys, numpy as np
R=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'judge_rates.json'))
t=R['t']
z=np.load('e3p.npz'); pats=['ABC','AB-','A-C','A--','-BC','-B-','--C']
N={p:z[p.replace('-','_')].astype(np.int64) for p in pats}
inA=[p for p in pats if 'A' in p]; inB=[p for p in pats if 'B' in p]; inC=[p for p in pats if 'C' in p]
def score(tr, lam, seed=0, reps=2):
    rng=np.random.default_rng(seed); out=[]
    for _ in range(reps):
        T={p:rng.binomial(N[p], min(max(tr[p],0),1)) for p in pats}
        tot=sum(T.values())+rng.poisson(lam,len(N['ABC']))
        res=[]
        for S in (inA,inB,inC):
            tp=sum(T[p] for p in S); pred=sum(N[p] for p in S); fp=pred-tp; fn=tot-tp
            with np.errstate(invalid='ignore',divide='ignore'): f=1.25*tp/(1.25*tp+0.25*fn+fp)
            f=np.where((pred==0)&(tot==0),1.0,np.where((pred==0)|(tot==0),0.0,f)); res.append(f.mean())
        out.append(res)
    return np.mean(out,0)
def fit(tr, idx, target):
    lo,hi=0.0,2.0
    s=score(tr,0.0,reps=1)
    if s[idx]<target: return 0.0, score(tr,0.0)
    for _ in range(20):
        lam=(lo+hi)/2; s=score(tr,lam,reps=1)
        if s[idx]>target: lo=lam
        else: hi=lam
    return lam, score(tr,lam)
print('truth rates used:', {p:round(t[p],3) for p in pats})
for name,idx,target,other,oidx,otarget in (('friend (B)',1,0.922,'Chavhan (C)',2,0.955),('Chavhan (C)',2,0.955,'friend (B)',1,0.922)):
    lam,s=fit(t,idx,target)
    print(f"fit to {name}={target}: missed-by-all {lam:.3f}/entity -> YOURS(A) {s[0]:.4f} | {name} {s[idx]:.4f} | CHECK {other}: predicted {s[oidx]:.4f} vs actual {otarget}")
