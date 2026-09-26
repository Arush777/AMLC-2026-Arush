"""ADD(L2 LALLFR) on top of final hybrid A under F6's P2 protocol (f6plus's faithful port p2.py: IDX universe, eb Poisson-Gamma
estimator, F6's TUNE/REPORT halves), scored on the labelled overlap O only (HOLD ∩ our 300k). Threshold chosen on one half."""
import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/f6plus/scripts')
import polars as pl, numpy as np
import p2
W = '/home/arush/amlc_ws/agents/r2/usin_combo/work'
V = pl.read_parquet('/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet')
O = pl.read_parquet(f'{W}/O_s1.parquet').select('s1_id')
s1m = pl.read_parquet(f'{W}/f6_map_s1.parquet', columns=['di', 'entity_id']).rename({'entity_id': 's1_id'})
pm = pl.read_parquet(f'{W}/f6_map_pool.parquet', columns=['qi', 'entity_id', 'src', 'grp', 's1']).rename({'entity_id': 'cand_id'})
scored = p2._HOLD.join(s1m.join(O, on='s1_id').select('di'), on='di')
print('scored O S1 by half/country:', scored.group_by('half', 'country').len().sort('half', 'country').rows())
E = p2.Evaluator(V, scored=scored)
Y = pl.read_parquet('/home/arush/amlc_ws/agents/r2/f6plus/work/hold_A_final_Y.parquet')
zq = Y.filter(pl.col('pnew').is_not_null()).select('qi').unique()
Yn = Y.join(zq, on='qi', how='anti').select('qi', 'di', 'src', 'p')
Yz = Y.join(zq, on='qi', how='semi').select('qi', 'di', 'src', pl.col('pnew').fill_null(0.0).alias('p'))
Dn = p2.decide_m(Yn, 0.5, 0.3, cap2=10**6, cap3=10**6); Dz = p2.decide_m(Yz, 0.65, 0.4, cap2=10**6, cap3=10**6)
D = pl.concat([Dn.select('qi', 'di', 'src', 'p'), Dz.select('qi', 'di', 'src', 'p')])
D = D.with_columns(pl.col('p').rank('ordinal', descending=True).over(['di', 'src']).alias('_r'))
DA = D.filter(((pl.col('src') == 2) & (pl.col('_r') <= 5)) | ((pl.col('src') == 3) & (pl.col('_r') <= 6))).select('qi', 'di', 'src')
DF = p2.decide_m(E.Vx, 0.5, 0.3).select('qi', 'di', 'src')
vis_q = E.Vx.select('qi').unique()
# candidate adds from our L2 OOF on O
L = pl.read_parquet(f'{W}/oof_LALLFR.parquet', columns=['s1_id', 'cand_id', 'label', 'cal']).filter(pl.col('cal') >= 0.9).join(O, on='s1_id')
L = L.join(s1m.with_columns(pl.col('di').cast(pl.Int32)), on='s1_id').join(pm.with_columns(pl.col('qi').cast(pl.Int32)), on='cand_id')          # vendors outside F6's pool (ENC records) drop out: invisible
L = L.join(vis_q, on='qi')                                   # only vendors inside the IDX window are visible
L = L.with_columns(pl.col('label').cast(pl.Int8))
A_owned = DA.select('qi').unique(); A_s1 = DA.select('di').unique()
Lc = L.join(A_owned, on='qi', how='anti').join(A_s1, on='di', how='semi').sort('cal', descending=True).unique('qi', keep='first')
base = E.evaluate_D(DA)
f6b = E.evaluate_D(DF)
print('A vs F6 on O (eb):', {k: round(base[k] - f6b[k], 5) for k in base if k != 'perS1'})


def with_caps(add):
    cnt = DA.join(A_s1, on='di').group_by('di', 'src').len().rename({'len': 'nb'})
    tot = DA.group_by('di').len().rename({'len': 'nt'})
    a = add.join(cnt, on=['di', 'src'], how='left').join(tot, on='di', how='left').with_columns(pl.col('nb').fill_null(0), pl.col('nt').fill_null(0))
    a = a.with_columns(pl.col('cal').rank('ordinal', descending=True).over(['di', 'src']).alias('r'), pl.col('cal').rank('ordinal', descending=True).over('di').alias('rt'))
    cap = pl.when(pl.col('src') == 2).then(5).otherwise(6)
    return a.filter((pl.col('nb') + pl.col('r') <= cap) & (pl.col('nt') + pl.col('rt') <= 11))


res = {}
for t in (0.9, 0.95, 0.97, 0.98, 0.99, 0.995):
    add = with_caps(Lc.filter(pl.col('cal') >= t))
    Dnew = pl.concat([DA.join(E.Vx.select('qi', 'di', 'label', 'grp'), on=['qi', 'di']).select('qi', 'di', 'label', 'grp'), add.select(pl.col('qi').cast(pl.Int32), pl.col('di').cast(pl.Int32), pl.col('label').cast(pl.Int8), 'grp')])
    r = E.evaluate_D(Dnew)
    res[t] = {k: r[k] - base[k] for k in r if k != 'perS1'}
    print(f't={t}: adds {add.height} (TP {int(add["label"].sum())}, D_v {add.filter((pl.col("label") == 0) & (pl.col("grp") == "D_v")).height}, '
          f'HOLD-other {add.filter((pl.col("label") == 0) & (pl.col("grp") == "HOLD")).height}) | ' +
          '  '.join(f'{h[:3]}-{c}: {res[t][(h, c)]:+.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India')), flush=True)
for tune, rep in (('TUNE', 'REPORT'), ('REPORT', 'TUNE')):
    bt = max(res, key=lambda t: res[t][(tune, 'mix')])
    print(f'threshold chosen on {tune}: t={bt} -> {rep}: US {res[bt][(rep, "US")]:+.5f}  IN {res[bt][(rep, "India")]:+.5f}')
