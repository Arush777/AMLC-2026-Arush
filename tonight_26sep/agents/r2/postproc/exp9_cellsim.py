"""EXP9: middle-ground test-density simulation. Only orphan vendors in the number-shift cell (their best-scored candidate S1 is on
the same street with the house number shifted by 1..21; label-free test fact: this cell is x2 in test) are duplicated (w.p. 1.0);
all other orphans stay at train density. Evaluate the France recipe on the India rehearsal."""
import sys, numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I, exp2_lib as E2
exec(open('/home/arush/amlc_ws/agents/r2/postproc/exp7_fill.py').read().split('# ---------------- (b) India rehearsal')[0])
d = I.load('india')
D = describe(d.select('s1_id', 'cand_id')).select('s1_id', 'cand_id', 'same_st', 'dnum')
x = d.select('s1_id', 'cand_id', 'p_blend').join(D, on=['s1_id', 'cand_id'])
best = x.sort('p_blend', descending=True).unique('cand_id', keep='first')
cell = best.filter(pl.col('same_st') & pl.col('dnum').is_between(1, 21)).select('cand_id')
pairs = pl.read_parquet(f'{W}/f2/data/pairs.parquet').select(pl.col('b').alias('cand_id'))
orph = d.select('cand_id').unique().join(pairs, on='cand_id', how='anti')
dup_v = orph.join(cell, on='cand_id', how='semi')
print(f'orphans {orph.height:,}; in the number-shift cell {dup_v.height:,} (duplicated)', flush=True)
sim = pl.concat([d, d.join(dup_v, on='cand_id', how='semi').with_columns(pl.col('cand_id') + '#dup')])
ev = I.evaluator(sim); is2 = sim['is2'].to_numpy(); p = sim['p_blend'].to_numpy().astype(np.float64)
s0, _ = ev.decode(p); f0 = I.report(ev, s0, 'cell-sim: blend base')
pu = E2.u1(sim, 'p_blend', 0.5); su, _ = ev.decode(pu)
I.report(ev, su, 'cell-sim: U1 x0.5', f0)
for t in (0.6, 0.7):
    I.report(ev, su & I.vendor_rule(ev, pu, t, 0.3, is2=is2), f'cell-sim: U1 x0.5 + veto ({t}, 0.3)', f0)
    I.report(ev, s0 & I.vendor_rule(ev, p, t, 0.3, is2=is2), f'cell-sim: veto only ({t}, 0.3)', f0)
