"""Closest labelled analog of France FILL: a word that marks decoys in the TRAINING country but is truth-neutral in the TARGET.
'partners': US decoy word (label-free decoy-signature rate 0.548), India neutral (0.022). US-only recipe scoring India (rehearsal):
same-address pairs whose only added word(s) are 'partners' (<= 1 dropped) -> acceptance rate, truth, and value of adding the rejected."""
import sys, numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I
exec(open('/home/arush/amlc_ws/agents/r2/postproc/exp7_fill.py').read().split('# ---------------- (b) India rehearsal')[0])
d = I.load('india'); D = describe(d.select('s1_id', 'cand_id')); ev = I.evaluator(d); y = ev.y == 1
pb = d['p_blend'].to_numpy().astype(np.float64); sb, _ = ev.decode(pb); f0 = float(ev.score_mask(sb).mean())
taken = np.zeros(int(ev.cand_codes.max()) + 1, bool); taken[ev.cand_codes[sb]] = True
for words in (['partners'], ['center'], ['services'], ['service'], ['company'], ['corporation'], ['associates'], ['sons'], ['and']):
    f = D.with_columns(fill_flag(D, set(words)).alias('f'))['f'].to_numpy()
    if f.sum() == 0: print(words, 'no pattern pairs'); continue
    add = f & ~sb & ~taken[ev.cand_codes]; add = I.H.one_parent_mask(add, ev.cand_codes, pb)
    f1 = float(ev.score_mask(sb | add).mean())
    print(f'{str(words):16s} same-address pattern pairs {int(f.sum()):6,d} true {y[f].mean():.3f} | blend accepts {sb[f].mean():.3f} (accepted true {y[f & sb].mean() if (f & sb).sum() else 0:.3f}) | '
          f'rejected+unused {int(add.sum()):5,d} true {y[add].mean() if add.sum() else 0:.3f} -> dF if added {f1 - f0:+.5f}', flush=True)
