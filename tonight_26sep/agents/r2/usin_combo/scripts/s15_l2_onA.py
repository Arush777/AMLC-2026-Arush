import sys, zlib
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
import onA as E
from onA import *
BF = F(pl.col('sF'))
A = pl.col('sA'); un = pl.col('ownA').is_null(); ne = pl.col('s1_id').is_in(A_S1)
print('=== head-to-head on O (vis-spread, IDX universe); base = A')
for m in ('ce', 'llm', 'lallf', 'lallfr', 'ladecf'):
    rule(f'ours {m} alone vs A', pl.col(f'sel_{m}'))
print('=== head-to-head, base = F6')
for m in ('lallf',):
    rule(f'ours {m} alone vs F6', pl.col(f'sel_{m}'), base=BF)
TS = (0.9, 0.95, 0.97, 0.98, 0.99, 0.995)
for m in ('lallf', 'lallfr', 'ladecf'):
    p = pl.col(f'p_{m}')
    print(f'=== ADD on top of A ({m})')
    for t in TS:
        rule(f'ADD {m} p>={t} unassigned nonempty', A | ((p >= t) & un & ne))
    for t in (0.95, 0.98, 0.99):
        rule(f'ADD {m} p>={t} unassigned (all S1)', A | ((p >= t) & un))
    print(f'=== DROP on top of A ({m})')
    for t in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1):
        rule(f'DROP A pairs with {m} p<={t}', A & ~(p.is_not_null() & (p <= t)))
print('=== ADD on top of F6 (reference)')
unF = pl.col('ownF').is_null(); F6S1 = T.filter(pl.col('sF')).select('s1_id').unique()['s1_id'].implode()
for t in (0.95, 0.98, 0.99):
    rule(f'F6 + ADD lallf p>={t} unassigned nonempty', pl.col('sF') | ((pl.col('p_lallf') >= t) & unF & pl.col('s1_id').is_in(F6S1)), base=BF)
# ---- cross-fitted threshold for ADD / DROP (lallf) on top of A
h = np.array([zlib.crc32(s.encode()) % 2 for s in E.O['s1_id'].to_list()])
halves = E.O.select('s1_id').with_columns(pl.Series('h', h))
O_all, T_all = E.O, E.T
for kind, grid, mk in (('ADD', TS, lambda t: A | ((pl.col('p_lallf') >= t) & un & ne)),
                       ('DROP', (0.001, 0.005, 0.01, 0.02, 0.05, 0.1), lambda t: A & ~(pl.col('p_lallf').is_not_null() & (pl.col('p_lallf') <= t)))):
    rep = []
    for tune in (0, 1):
        res = {}
        for half in (0, 1):
            ids = halves.filter(pl.col('h') == half)['s1_id'].implode()
            E.O = O_all.filter(pl.col('s1_id').is_in(ids)); E.T = T_all.filter(pl.col('s1_id').is_in(ids))
            E.BASE_A = E.F(pl.col('sA'))
            for t in grid:
                r = E.rule('x', mk(t), nb=0, show=False); res[(half, t)] = (r['US'], r['India'])
        bt = max(grid, key=lambda t: 0.3827 * res[(tune, t)][0] + 0.4675 * res[(tune, t)][1])
        rep.append((tune, bt, res[(1 - tune, bt)]))
    E.O, E.T = O_all, T_all; E.BASE_A = E.F(pl.col('sA'))
    print(f'cross-fit {kind} lallf on top of A:', [(f'tune {a}', f't={b}', f'report US {c[0]:+.5f} IN {c[1]:+.5f}') for a, b, c in rep],
          f'| mean report US {np.mean([c[0] for _, _, c in rep]):+.5f} IN {np.mean([c[1] for _, _, c in rep]):+.5f}')
