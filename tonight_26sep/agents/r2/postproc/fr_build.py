"""France decision sets with the India-validated post-processing (U1 set-context prior x0.5 + vendor veto (0.7, 0.3)).
(a) v3u      = v3blend recipe (0.8/0.2 logit blend of fv2 v2 + v2_nollm, S1-centric E[F0.5] + one-parent), with U1 x0.5
               applied to the blend p before decoding, then the vendor veto (keep a pair only if it is its vendor's best
               S1 with p >= 0.7 and margin >= 0.3; caps 5 S2 / 6 S3 per S1).
(b) v3u_f6op = (a) + F6-selected pairs with U1-adjusted p >= 0.3 whose vendor is unassigned (same second-opinion rule as
               heur/sel_v3_blend_f6op.parquet).
Checks: reproduces heur/sel_v3_blend.parquet and heur/sel_v3_blend_f6op.parquet exactly before changing anything."""
import sys, time, types
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import harness as H, ind as I, exp2_lib as E2
lg, sg = I.lg, I.sg
t0 = time.time(); W = I.W; P = I.P
V = f'{W}/fv2/runs'

# centring constant of U1 on the France-route recipe's own US/IN OOF (same blend)
oa = pl.read_parquet(f'{V}/v2/oof.parquet', columns=['s1_id', 'cand_id', 'cal']).rename({'cal': 'pa'})
ob = pl.read_parquet(f'{V}/v2_nollm/oof.parquet', columns=['s1_id', 'cand_id', 'cal']).rename({'cal': 'pb'})
o = oa.join(ob, on=['s1_id', 'cand_id'], how='inner', maintain_order='left'); assert o.height == oa.height
o = o.with_columns(pl.Series('p', sg(0.8 * lg(o['pa'].to_numpy().astype(np.float64)) + 0.2 * lg(o['pb'].to_numpy().astype(np.float64)))))
c0 = E2.centring(o, 'p'); del o, oa, ob
print(f'U1 centring constant on the France-route US/IN OOF: {c0:.4f} (India rehearsal recipe: {E2.C0_INDIA_REHEARSAL}) [{time.time()-t0:.0f}s]', flush=True)

A = pl.read_parquet(f'{V}/v2/fr_pred/pair_probs.parquet', columns=['s1_id', 'cand_id', 'cal']).rename({'cal': 'pa'})
B = pl.read_parquet(f'{V}/v2_nollm/fr_pred/pair_probs.parquet', columns=['s1_id', 'cand_id', 'cal']).rename({'cal': 'pb'})
d = A.join(B, on=['s1_id', 'cand_id'], how='inner'); assert d.height == A.height == B.height
p = sg(0.8 * lg(d['pa'].to_numpy().astype(np.float64)) + 0.2 * lg(d['pb'].to_numpy().astype(np.float64)))
d = d.with_columns(pl.Series('p', p), pl.col('cand_id').str.starts_with('S2').alias('is2'))
s1c, _ = H.factorize(d['s1_id'].to_numpy()); vc, _ = H.factorize(d['cand_id'].to_numpy()); E = int(s1c.max()) + 1
ev = types.SimpleNamespace(s1_codes=s1c, cand_codes=vc)


def decode(pp):
    sel, k, ef = H.decode_expected_f(s1c, pp, E, n_jobs=12)
    return H.one_parent_mask(sel, vc, pp)


def as_pairs(mask, pp=None):
    x = d.filter(pl.Series(mask)).select('s1_id', 'cand_id')
    return x if pp is None else x.with_columns(pl.Series('p', pp[mask]))


key = ['s1_id', 'cand_id']
sel0 = decode(p)
ref = pl.read_parquet(f'{W}/heur/sel_v3_blend.parquet').select(key)
s0 = as_pairs(sel0)
print(f'reproduce v3blend: mine {s0.height:,} vs heur {ref.height:,}; only mine {s0.join(ref, on=key, how="anti").height}, only heur {ref.join(s0, on=key, how="anti").height} [{time.time()-t0:.0f}s]', flush=True)
f6 = pl.read_parquet(f'{W}/heur/sel_F6.parquet').select(key)


def second_opinion(sel_mask, pp, gate=0.3):
    base = as_pairs(sel_mask, pp)
    cand = d.select(key).with_columns(pl.Series('p', pp), pl.Series('sel', sel_mask)).join(f6, on=key).filter(~pl.col('sel') & (pl.col('p') >= gate)).sort('p', descending=True)
    cand = cand.join(base.select('cand_id'), on='cand_id', how='anti').unique('cand_id', keep='first', maintain_order=True)
    return pl.concat([base, cand.select(key + ['p'])]), cand.height


s0op, nadd0 = second_opinion(sel0, p)
refop = pl.read_parquet(f'{W}/heur/sel_v3_blend_f6op.parquet').select(key)
print(f'reproduce v3blend_f6op: mine {s0op.height:,} (+{nadd0:,}) vs heur {refop.height:,}; only mine {s0op.join(refop, on=key, how="anti").height}, only heur {refop.join(s0op, on=key, how="anti").height}', flush=True)

pu = E2.u1(d, 'p', 0.5, c0)
sel_u = decode(pu)
veto = I.vendor_rule(ev, pu, 0.7, 0.3, is2=d['is2'].to_numpy())
variants = {'v3_u1': sel_u, 'v3_veto': sel0 & I.vendor_rule(ev, p, 0.7, 0.3, is2=d['is2'].to_numpy()), 'v3u': sel_u & veto}
out = {}
for nm, m in variants.items():
    out[nm] = as_pairs(m, pu if nm != 'v3_veto' else p)
out['v3u_f6op'], nadd = second_opinion(variants['v3u'], pu)
print(f'second opinion on v3u: +{nadd:,} F6-selected pairs with U1-adjusted p >= 0.3', flush=True)
N = 259452
for nm, x in out.items():
    b = refop if nm.endswith('f6op') else ref
    add = x.select(key).join(b, on=key, how='anti'); rem = b.join(x.select(key), on=key, how='anti')
    agree = x.select(key).join(f6, on=key).height
    print(f'{nm:10s}: {x.height:,} pairs ({x.height / N:.4f}/S1, empty {(N - x["s1_id"].n_unique()) / N:.4f}) vs base {"v3blend_f6op" if nm.endswith("f6op") else "v3blend"}: '
          f'+{add.height:,} / -{rem.height:,}; F6 selects {add.join(f6, on=key).height:,} of the added and {rem.join(f6, on=key).height:,} of the removed; '
          f'agreement with F6 {agree / x.height:.4f}', flush=True)
    x.select(key).write_parquet(f'{P}/sel/fr_{nm}.parquet')
for nm, x in (('v3blend', ref), ('v3blend_f6op', refop), ('F6', f6)):
    print(f'{nm:12s}: {x.height:,} pairs ({x.height / N:.4f}/S1, empty {(N - x["s1_id"].n_unique()) / N:.4f})')
# what the U1+veto removals / additions look like (vs v3blend)
x = out['v3u'].select(key)
dd = d.select(key).with_columns(pl.Series('pu', pu), pl.Series('p', p))
rem = ref.join(x, on=key, how='anti').join(dd, on=key, how='left')
add = x.join(ref, on=key, how='anti').join(dd, on=key, how='left')
print('removed pairs: p quantiles', rem['p'].quantile(0.1), rem['p'].median(), rem['p'].quantile(0.9), '| pu median', rem['pu'].median())
print('added pairs:   p quantiles', add['p'].quantile(0.1), add['p'].median(), add['p'].quantile(0.9), '| pu median', add['pu'].median())
rem.write_parquet(f'{P}/data/fr_v3u_removed.parquet'); add.write_parquet(f'{P}/data/fr_v3u_added.parquet')
print(f'done [{time.time()-t0:.0f}s]')
