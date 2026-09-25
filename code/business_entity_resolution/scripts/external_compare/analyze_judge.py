import json, re, glob, sys, numpy as np, collections
K={it['id']:it for it in json.load(open('judge_key/items_key.json'))}
J={}
for f in glob.glob((sys.argv[1] if len(sys.argv)>1 else 'judge_out')+'/*.txt'):
    for line in open(f):
        m=re.match(r'^\s*#?(\d{4})\s*[:,\t ]\s*(\d{1,3}(?:\.\d+)?)\s*%?\s*$', line)
        if m and int(m.group(1)) in K: J[int(m.group(1))]=min(100.0,float(m.group(2)))/100
print(f"judged {len(J)}/{len(K)} items; missing {len(K)-len(J)}")
tr=[(J[i],K[i]['lbl'],K[i]['kind']) for i in K if K[i]['src']=='train' and i in J]
p=np.array([x[0] for x in tr]); y=np.array([x[1] for x in tr])
from itertools import product
auc=np.mean([ (a>b)+0.5*(a==b) for a,b in product(p[y==1],p[y==0])])
sens=np.mean(p[y==1]>=0.5); spec=np.mean(p[y==0]<0.5)
print(f"JUDGE ON {len(tr)} LABELLED TRAIN ITEMS: AUC {auc:.3f} | threshold 50: sensitivity {sens:.3f} (true pairs called same), specificity {spec:.3f} (wrong pairs called different), accuracy {np.mean((p>=0.5)==y):.3f}")
for k in sorted(set(x[2] for x in tr)):
    pk=np.array([x[0] for x in tr if x[2]==k]); print(f"   {k:20s} n={len(pk):3d}  called SAME {np.mean(pk>=0.5):.2f}  mean P {pk.mean():.2f}")
def rg(obs): return float(np.clip((obs+spec-1)/(sens+spec-1),0,1))
te=[i for i in K if K[i]['src']=='test' and i in J]
pats=['ABC','AB-','A-C','A--','-BC','-B-','--C']
rng=np.random.default_rng(0)
t={}
print("\nTEST PAIRS BY AGREEMENT PATTERN (A=yours, B=friend 0.922, C=Chavhan 0.955): judge says SAME")
for pt in pats:
    v=np.array([J[i]>=0.5 for i in te if K[i]['kind']==pt]); pp=np.array([J[i] for i in te if K[i]['kind']==pt])
    bs=[rg(rng.choice(v,len(v)).mean()) for _ in range(2000)]
    t[pt]=rg(v.mean())
    byc={c: np.mean([J[i]>=0.5 for i in te if K[i]['kind']==pt and K[i]['country']==c]) for c in ('France','India','US')}
    print(f"  {pt}: n={len(v):2d} raw SAME {v.mean():.2f} (mean P {pp.mean():.2f}) -> corrected true-rate {t[pt]:.2f} [95% CI {np.percentile(bs,2.5):.2f}-{np.percentile(bs,97.5):.2f}]  by country F/I/US {byc['France']:.2f}/{byc['India']:.2f}/{byc['US']:.2f}")
json.dump(dict(t=t,sens=sens,spec=spec), open((sys.argv[2] if len(sys.argv)>2 else 'judge_rates.json'),'w'))
