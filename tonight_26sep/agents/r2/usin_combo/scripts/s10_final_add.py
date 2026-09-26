"""Final ADD-rule evaluation: variants x thresholds on O (vis estimator = FPs seen through F6's HOLD universe with F6's
test-exposure weights), plus 2-fold cross-fitted threshold choice (choose t on one crc32 half of O, report on the other)."""
import sys, zlib
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
import evalO2 as E
from evalO2 import *
F6 = pl.col('sel_f6')
f6s1 = T.filter(pl.col('sel_f6')).select('s1_id').unique()['s1_id'].implode()
nonempty = pl.col('s1_id').is_in(f6s1)
un = pl.col('f6_owner').is_null()
rows = []
TS = (0.9, 0.95, 0.97, 0.98, 0.99, 0.995)
for m in ('ce', 'llm'):
    p = pl.col(f'p_{m}')
    for t in TS:
        rows.append(run(f'ADD_{m}_p>={t}_un', F6, (p >= t) & un, vises=('vis',)))
        rows.append(run(f'ADD_{m}_p>={t}_un_f6nonempty', F6, (p >= t) & un & nonempty, vises=('vis',)))
R = show(rows)
R.write_parquet(f'{W}/s10_add.parquet')
# ---- 2-fold cross-fit on O halves
h = np.array([zlib.crc32(s.encode()) % 2 for s in E.O['s1_id'].to_list()])
halves = E.O.select('s1_id').with_columns(pl.Series('h', h))
O_all, T_all = E.O, E.T
for m in ('ce',):
    p = pl.col(f'p_{m}')
    for variant, extra in (('un', pl.lit(True)), ('un_f6nonempty', nonempty)):
        rep = []
        for tune in (0, 1):
            res = {}
            for half in (tune, 1 - tune):
                ids = halves.filter(pl.col('h') == half)['s1_id'].implode()
                E.O = O_all.filter(pl.col('s1_id').is_in(ids)); E.T = T_all.filter(pl.col('s1_id').is_in(ids)); E.BASE = None
                for t in TS:
                    r = E.run('x', F6, (p >= t) & un & extra, nboot=0, vises=('vis',))
                    res[(half, t)] = (r['US_vis'], r['India_vis'])
            # choose t on tune half by LB-weighted US/IN gain, report on the other half
            best_t = max(TS, key=lambda t: 0.3827 * res[(tune, t)][0] + 0.4675 * res[(tune, t)][1])
            rep.append((tune, best_t, res[(1 - tune, best_t)]))
        E.O, E.T, E.BASE = O_all, T_all, None
        print(f'cross-fit {m} {variant}:', [(f'tune half {a}', f't={b}', f'report US {c[0]:+.5f} IN {c[1]:+.5f}') for a, b, c in rep],
              f'mean report US {np.mean([c[0] for _, _, c in rep]):+.5f} IN {np.mean([c[1] for _, _, c in rep]):+.5f}')
