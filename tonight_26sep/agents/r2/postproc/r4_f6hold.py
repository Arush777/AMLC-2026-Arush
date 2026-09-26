"""R4 on top of F6's US/IN decisions, measured on F6's labelled HOLD with F6's own rule (t 0.5, m 0.3) and F6's P2 protocol
(IDX shrink to test S1 counts + EB spreading of false merges at test exposure), via the f6plus port (p2_f6plus.py, copied).
R4: a no-address vendor whose name core matches exactly one S1 of its country (uniqueness over the IDX index = test-size
S1 set) is added to that S1 if F6 left the vendor unassigned; one parent per vendor; cap 11 per S1 (and F6's 5/6 per source
reported separately). Labels of added pairs outside F6's candidate set come from train gt (vendor's true S1)."""
import sys, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import p2_f6plus as p2
t0 = time.time(); W = '/home/arush/amlc_ws'
V = pl.read_parquet(f'{W}/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet')
import os
IDX = os.environ.get('IDX', '1') == '1'
E = p2.Evaluator(V, idx=IDX)
print('IDX shrink' if IDX else 'FULL train index (uniqueness and F6 features both at train scale)', flush=True)
s1map = pl.read_parquet(f'{W}/agents/r2/usin_combo/work/f6_map_s1.parquet').select('di', pl.col('entity_id').alias('s1_id'), 'country').with_columns(pl.col('di').cast(pl.Int64))
pool = pl.read_parquet(f'{W}/agents/r2/usin_combo/work/f6_map_pool.parquet').select(pl.col('qi').cast(pl.Int64), pl.col('entity_id').alias('cand_id'), 'src', 'country', pl.col('s1').alias('true_s1'), 'grp')
Vx = E.Vx.with_columns(pl.col('qi').cast(pl.Int64), pl.col('di').cast(pl.Int64))
D0 = p2.decide_m(E.Vx, 0.5, 0.3).with_columns(pl.col('qi').cast(pl.Int64), pl.col('di').cast(pl.Int64))
r0 = E.evaluate_D(D0.select('qi', 'di', 'label', 'grp'))
print(f'F6 rule (0.5, 0.3): ' + ', '.join(f'{h}_{c} {v:.5f}' for (h, c), v in sorted((k, v) for k, v in r0.items() if k != 'perS1')) + f' [{time.time()-t0:.0f}s]', flush=True)

keep = (p2._KEEP.with_columns(pl.col('di').cast(pl.Int64)) if IDX else s1map.select('di')).join(s1map, on='di')
n1 = pl.read_parquet(f'{W}/blocks/norm/s1.parquet', columns=['entity_id', 'name_core']).rename({'entity_id': 's1_id'})
u = keep.join(n1, on='s1_id').filter(pl.col('name_core').fill_null('') != '').group_by('country', 'name_core').agg(
    pl.col('di').first(), pl.col('s1_id').first(), pl.len().alias('k')).filter(pl.col('k') == 1).drop('k')
vt = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=['entity_id', 'raw_address', 'name_core']) for t in ('s2', 's3')]).rename({'entity_id': 'cand_id'})
vq = Vx.select('qi').unique().join(pool, on='qi')
r4 = vq.join(vt.filter(pl.col('raw_address').fill_null('').str.strip_chars() == ''), on='cand_id').join(u, on=['country', 'name_core'])
r4 = r4.with_columns((pl.col('true_s1') == pl.col('s1_id')).fill_null(False).cast(pl.Int8).alias('label'))
print(f'R4 key pairs among V vendors: {r4.height:,} (true {r4["label"].mean():.3f}) by country', dict(r4.group_by('country').len().iter_rows()), flush=True)
adds = r4.join(D0.select('qi', 'di'), on=['qi', 'di'], how='anti').join(D0.select('qi'), on='qi', how='anti').unique('qi', keep='first')
# cap 11 per S1 including F6's existing picks
cnt = D0.group_by('di').len().rename({'len': 'n0'})
adds = adds.join(cnt, on='di', how='left').with_columns(pl.col('n0').fill_null(0)).with_columns(pl.int_range(pl.len()).over('di').alias('r')).filter(pl.col('n0') + pl.col('r') < 11)
# F6's per-source caps (5 S2 / 6 S3) as a variant
c2 = D0.group_by('di', 'src').len().rename({'len': 'ns'})
adds_src = adds.join(c2, on=['di', 'src'], how='left').with_columns(pl.col('ns').fill_null(0)).with_columns(pl.int_range(pl.len()).over('di', 'src').alias('rs')).filter(
    pl.col('ns') + pl.col('rs') < pl.when(pl.col('src') == 2).then(5).otherwise(6))
hold = keep.join(p2._HOLD.select(pl.col('di').cast(pl.Int64)), on='di', how='semi').select('di')
for nm, A in (('R4 (cap 11 per S1)', adds), ('R4 (F6 caps 5 S2 / 6 S3)', adds_src)):
    Ah = A.join(hold, on='di', how='semi')
    D1 = pl.concat([D0.select('qi', 'di', 'label', 'grp'), A.select('qi', 'di', pl.col('label'), 'grp')])
    r1 = E.evaluate_D(D1)
    print(f'\n== {nm}: added {A.height:,} pairs, {Ah.height:,} on scored HOLD S1 (true {Ah["label"].mean():.3f}; grp', dict(Ah.group_by('grp').len().iter_rows()), ')', flush=True)
    for c in ('US', 'India'):
        a = Ah.filter(pl.col('country') == c)
        print(f'   {c:6s} adds on HOLD S1 {a.height:5,d} precision {a["label"].mean():.3f} | dF TUNE {r1[("TUNE", c)] - r0[("TUNE", c)]:+.5f} REPORT {r1[("REPORT", c)] - r0[("REPORT", c)]:+.5f}', flush=True)
    print(f'   mix    dF TUNE {r1[("TUNE", "mix")] - r0[("TUNE", "mix")]:+.5f} REPORT {r1[("REPORT", "mix")] - r0[("REPORT", "mix")]:+.5f}', flush=True)
    # lin estimator as a cross-check
    rl0 = E.evaluate_D(D0.select('qi', 'di', 'label', 'grp'), est='lin'); rl1 = E.evaluate_D(D1, est='lin')
    print('   lin estimator dF: ' + ', '.join(f'{h}_{c} {rl1[(h, c)] - rl0[(h, c)]:+.5f}' for h in ('TUNE', 'REPORT') for c in ('US', 'India', 'mix')), flush=True)
print(f'done [{time.time()-t0:.0f}s]')
