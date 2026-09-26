"""EXP3 (India rehearsal, real labels): R-family rules judged on the model's SELECTED pairs, and candidate-recall keys
(pairs added outside the selection, incl. outside the candidate set). Base selections: blend (0.97210) and
blend + U1 x0.5 + vendor veto (0.7, 0.3). Uniqueness of keys is computed over ALL train S1 of the country
(test analog: all test S1 of the country). Labels only from train gt."""
import sys, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I
import exp2_lib as E2
t0 = time.time(); W = I.W
C = sys.argv[1] if len(sys.argv) > 1 else 'India'

d = I.load('india')
ev = I.evaluator(d)
p = d['p_blend'].to_numpy().astype(np.float64)
sel_base, _ = ev.decode(p)
pu = E2.u1(d, 'p_blend', 0.5)
sel_u, _ = ev.decode(pu); sel_u &= I.vendor_rule(ev, pu, 0.7, 0.3, is2=d['is2'].to_numpy())
print(f'base F {ev.score_mask(sel_base).mean():.5f}; U1+veto F {ev.score_mask(sel_u).mean():.5f} [{time.time()-t0:.0f}s]', flush=True)

cols = ['entity_id', 'raw_address', 'name_core', 'name_tokens', 'name_spaceless', 'name_is_domain_form', 'addr_street_number', 'addr_street', 'addr_city']
s1 = pl.read_parquet(f'{W}/blocks/norm/s1.parquet', columns=cols + ['country']).filter(pl.col('country') == C).drop('country')
ven = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=cols + ['country']).filter(pl.col('country') == C).drop('country') for t in ('s2', 's3')])
gt = pl.read_parquet(f'{W}/f2/data/pairs.parquet').rename({'a': 's1_id', 'b': 'cand_id'})
uni = d.select('s1_id').unique()
print(f'{C}: S1 {s1.height:,}, vendors {ven.height:,}, universe S1 {uni.height:,} [{time.time()-t0:.0f}s]', flush=True)
noaddr = pl.col('raw_address').fill_null('').str.strip_chars() == ''
s1k = s1.with_columns(noaddr.alias('s_noaddr'))


def uniq(col):
    return s1k.filter(pl.col(col).fill_null('') != '').group_by(col).agg(pl.col('entity_id').first().alias('s1_id'), pl.len().alias('k')).filter(pl.col('k') == 1).drop('k')


u_core = uniq('name_core'); u_sp = uniq('name_spaceless')
V = ven.with_columns(noaddr.alias('v_noaddr'))
S = s1k.select(pl.col('entity_id').alias('s1_id'), pl.col('addr_street_number').alias('n1'), pl.col('addr_street').alias('st1'), pl.col('addr_city').alias('ci1'))
K = {}
K['K1_R4_noaddr_uniqcore'] = V.filter('v_noaddr').join(u_core, on='name_core').select('s1_id', pl.col('entity_id').alias('cand_id'))
kc = V.filter(~pl.col('v_noaddr')).join(u_core, on='name_core').join(S, on='s1_id')
K['K2_addr_uniqcore_samenum'] = kc.filter((pl.col('addr_street_number') == pl.col('n1')).fill_null(False)).select('s1_id', pl.col('entity_id').alias('cand_id'))
K['K2b_addr_uniqcore_samestreet'] = kc.filter((pl.col('addr_street') == pl.col('st1')).fill_null(False)).select('s1_id', pl.col('entity_id').alias('cand_id'))
K['K4_addr_uniqcore_samecity'] = kc.filter((pl.col('addr_city') == pl.col('ci1')).fill_null(False)).select('s1_id', pl.col('entity_id').alias('cand_id'))
K['K5_addr_uniqcore_any'] = kc.select('s1_id', pl.col('entity_id').alias('cand_id'))
K['K3_domain_uniqspaceless'] = V.filter('name_is_domain_form').join(u_sp, on='name_spaceless').select('s1_id', pl.col('entity_id').alias('cand_id'))

cand = d.select('s1_id', 'cand_id', 'label')
for nm, sel in (('base', sel_base), ('U1+veto', sel_u)):
    S_sel = d.filter(pl.Series(sel)).select('s1_id', 'cand_id')
    taken = S_sel.select('cand_id')
    f0 = float(ev.score_mask(sel).mean())
    print(f'\n== additions on top of selection "{nm}" (F {f0:.5f}, {S_sel.height:,} pairs)', flush=True)
    for kn, kp in K.items():
        kp = kp.join(uni, on='s1_id', how='semi').unique()
        kp = kp.join(gt.with_columns(pl.lit(1).cast(pl.Int8).alias('y')), on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('y').fill_null(0))
        kp = kp.join(cand.select('s1_id', 'cand_id', pl.lit(True).alias('in_c')), on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('in_c').fill_null(False))
        already = kp.join(S_sel, on=['s1_id', 'cand_id'], how='semi')
        add = kp.join(S_sel, on=['s1_id', 'cand_id'], how='anti').join(taken, on='cand_id', how='anti').unique('cand_id', keep='first')
        # F0.5 after adding: per-S1 recount
        per = pl.concat([S_sel.join(gt.with_columns(pl.lit(1).alias('y')), on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('y').fill_null(0)).select('s1_id', 'y'),
                         add.select('s1_id', pl.col('y').cast(pl.Int32))]).group_by('s1_id').agg(pl.len().alias('k'), pl.col('y').sum().alias('tp'))
        nt = pl.DataFrame({'s1_id': ev.s1_uni, 'n': ev.n_true})
        x = nt.join(per, on='s1_id', how='left').fill_null(0)
        k, tp, n = (x[c].to_numpy().astype(float) for c in ('k', 'tp', 'n'))
        f = np.where(n == 0, (k == 0).astype(float), np.where(k == 0, 0.0, 5 * tp / (4 * k + n))).mean()
        print(f'  {kn:30s} key pairs {kp.height:7,d} (true {kp["y"].mean():.3f}) | already selected {already.height:6,d} | added {add.height:6,d} '
              f'(true {add["y"].mean() if add.height else 0:.3f}; in cands {add["in_c"].sum():,}) -> F {f:.5f} d {f - f0:+.5f}', flush=True)
print(f'done [{time.time()-t0:.0f}s]')
