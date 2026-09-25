"""Anchor-calibrated estimate. Truth rate of pattern P: t_P = sigmoid(a + b*logit(s_P)), s_P = judge mean P for the pattern.
(a,b) are solved so the model reproduces BOTH leaderboard scores (B=0.922, C=0.955); lam = true pairs per entity found by no file."""
import json, numpy as np
from scipy.optimize import least_squares
M=json.load(open('judge_pattern_means.json'))
z=np.load('e3p.npz'); pats=['ABC','AB-','A-C','A--','-BC','-B-','--C']
N={p:z[p.replace('-','_')].astype(np.int64) for p in pats}
inA=[p for p in pats if 'A' in p]; inB=[p for p in pats if 'B' in p]; inC=[p for p in pats if 'C' in p]
lg=lambda x: np.log(x/(1-x)); sg=lambda x: 1/(1+np.exp(-x))
def score(t, lam, seed=1):
    rng=np.random.default_rng(seed)
    T={p:rng.binomial(N[p], t[p]) for p in pats}; tot=sum(T.values())+rng.poisson(lam,len(N['ABC']))
    res=[]
    for S in (inA,inB,inC):
        tp=sum(T[p] for p in S); pred=sum(N[p] for p in S); fp=pred-tp; fn=tot-tp
        with np.errstate(invalid='ignore',divide='ignore'): f=1.25*tp/(1.25*tp+0.25*fn+fp)
        res.append(np.where((pred==0)&(tot==0),1.0,np.where((pred==0)|(tot==0),0.0,f)).mean())
    return np.array(res)
for judge in ('Haiku+Sonnet avg','Sonnet','Haiku'):
    s=M[judge]
    for lam in (0.0,0.03,0.06):
        f=lambda ab: score({p:sg(ab[0]+ab[1]*lg(s[p])) for p in pats}, lam)[1:]-np.array([0.922,0.955])
        r=least_squares(f,[3.0,3.0],diff_step=0.05,max_nfev=60)
        t={p:sg(r.x[0]+r.x[1]*lg(s[p])) for p in pats}; sc=score(t,lam,seed=7)
        print(f"{judge:17s} lam={lam:.2f}: fit residual {np.abs(r.fun).max():.4f} | truth rates "+" ".join(f"{p}:{t[p]:.3f}" for p in pats)+f" || YOURS {sc[0]:.4f} | friend {sc[1]:.4f} | Chavhan {sc[2]:.4f}")
