import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from onA import *
print('levels (O, vis-spread, IDX): F6', {c: round(v.mean(), 5) for c, v in F(pl.col('sF')).items()}, '| A', {c: round(v.mean(), 5) for c, v in BASE_A.items()})
rule('A vs F6 (sanity)', pl.col('sA'), base=F(pl.col('sF')))
A = pl.col('sA'); un = pl.col('ownA').is_null(); ne = pl.col('s1_id').is_in(A_S1)
for m in ('ce', 'llm'):
    p = pl.col(f'p_{m}')
    print(f'--- ADD ({m})')
    for t in (0.9, 0.95, 0.98, 0.99, 0.995):
        rule(f'ADD {m} p>={t} unassigned nonempty', A | ((p >= t) & un & ne))
    print(f'--- DROP ({m})')
    for t in (0.001, 0.005, 0.01, 0.05, 0.1):
        rule(f'DROP A pairs with {m} p<={t}', A & ~(p.is_not_null() & (p <= t)))
    rule(f'DROP A zone-decided pairs with {m} p<=0.01', A & ~(p.is_not_null() & (p <= 0.01) & pl.col('zone').fill_null(False)))
