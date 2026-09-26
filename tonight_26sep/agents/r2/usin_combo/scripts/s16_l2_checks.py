import sys, zlib
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
import onA as E
from onA import *
A = pl.col('sA'); un = pl.col('ownA').is_null(); ne = pl.col('s1_id').is_in(A_S1)
h = np.array([zlib.crc32(s.encode()) % 2 for s in E.O['s1_id'].to_list()])
halves = E.O.select('s1_id').with_columns(pl.Series('h', h))
O_all, T_all = E.O, E.T
for m in ('lallf', 'lallfr'):
    for t in (0.95, 0.98, 0.99):
        out = []
        for half in (0, 1):
            ids = halves.filter(pl.col('h') == half)['s1_id'].implode()
            E.O = O_all.filter(pl.col('s1_id').is_in(ids)); E.T = T_all.filter(pl.col('s1_id').is_in(ids)); E.BASE_A = E.F(pl.col('sA'))
            r = E.rule('x', A | ((pl.col(f'p_{m}') >= t) & un & ne), nb=0, show=False); out.append((round(r['US'], 5), round(r['India'], 5)))
        print(f'ADD {m} p>={t} nonempty, per crc32 half (US, IN):', out, flush=True)
E.O, E.T = O_all, T_all; E.BASE_A = E.F(pl.col('sA'))
# ---- FP-side cross-check on the full 300k: visible FP events of the ADD (A-unassigned vendors in A's universe) per 10k S1
Y = pl.read_parquet('/home/arush/amlc_ws/agents/r2/f6plus/work/hold_A_final_Y.parquet', columns=['qi'])
visq = Y.select('qi').unique().join(pm.select('qi', pl.col('entity_id').alias('cand_id'), 'grp'), on='qi')
ownA = dA.select('cand_id', pl.col('s1_id').alias('ownA'))
s1c = s1m.select(pl.col('entity_id').alias('s1_id'), 'country')
for m in ('lallf', 'lallfr', 'lgb_dense_ft_ce'):
    oof = pl.read_parquet(f'{W}/oof_{m.upper() if m.startswith("lall") else m}.parquet', columns=['s1_id', 'cand_id', 'label', 'cal'])
    nS = dict(oof.select('s1_id').unique().join(s1c, on='s1_id').group_by('country').len().iter_rows())
    Z = oof.filter((pl.col('label') == 0) & (pl.col('cal') >= 0.95)).join(visq, on='cand_id').join(ownA, on='cand_id', how='left').join(s1c, on='s1_id')
    for t in (0.95, 0.98, 0.99):
        z = Z.filter((pl.col('cal') >= t) & pl.col('ownA').is_null())
        r = {c: (z.filter((pl.col('country') == c) & (pl.col('grp') == 'D_v')).height, z.filter((pl.col('country') == c) & (pl.col('grp') == 'HOLD')).height) for c in ('US', 'India')}
        print(f'{m} t={t}: 300k-wide visible FP (D_v, HOLD-other) A-unassigned', r, '-> weighted events per 10k S1',
              {c: round((r[c][0] * W_D_TEST + r[c][1] * W_OI[c]) / nS[c] * 1e4, 2) for c in r})
    zO = T.filter((pl.col(f'p_{m}' if m.startswith('lall') else 'p_ce') >= 0.98) & ~A & un & pl.col('kind').is_in(['xd', 'xo']))
    nO = dict(O.group_by('country').len().iter_rows())
    rO = {c: (zO.filter((pl.col('country') == c) & (pl.col('kind') == 'xd')).height, zO.filter((pl.col('country') == c) & (pl.col('kind') == 'xo')).height) for c in ('US', 'India')}
    print(f'   on O at t=0.98:', rO, {c: round((rO[c][0] * W_D_TEST + rO[c][1] * W_OI[c]) / nO[c] * 1e4, 2) for c in rO})
