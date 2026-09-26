import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from evalO2 import *
F6 = pl.col('sel_f6')
rows = []
for m in ('ce', 'llm'):
    rows.append(run(f'ours_{m}_alone', pl.lit(False), pl.col(f'sel_{m}')))
for m in ('ce', 'llm'):
    p = pl.col(f'p_{m}')
    un = pl.col('f6_owner').is_null()
    for t in (0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995):
        rows.append(run(f'ADD_{m}_p>={t}_f6unassigned', F6, (p >= t) & un))
    rows.append(run(f'ADD_{m}_sel_f6unassigned', F6, pl.col(f'sel_{m}') & un))
    for t in (0.9, 0.95, 0.98):
        rows.append(run(f'ADD_{m}_p>={t}_un_inF6cands', F6, (p >= t) & un & pl.col('p_f6').is_not_null()))
    for t in (0.001, 0.01, 0.05):
        rows.append(run(f'DROP_{m}_p<={t}', F6 & ~(p.is_not_null() & (p <= t))))
R = show(rows)
R.write_parquet(f'{W}/s06_rules.parquet')
