"""EXP5: R3 (same address, one category word swapped for another, dissimilar) and other R-family removal rules judged on the
SELECTED pairs of: India rehearsal (unseen country: blend, blend+U1+veto), US OOF (in-country, same recipe) and F6's HOLD
decisions (in-domain, F6 rule 0.5/0.3, P2 eb). Category vocabulary per country, label-free and identical in construction for
every country: name-core tokens present in >= 0.1% of the country's S1 whose vendor/S1 frequency ratio is in [0.5, 2]
(generator-injected decoy words have ratios >> 2), minus 1-2 letter tokens. France gets the same construction."""
import sys, time, os
import numpy as np, polars as pl
from rapidfuzz import fuzz
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I, exp2_lib as E2
t0 = time.time(); W = I.W; P = I.P
cols = ['entity_id', 'name_core', 'addr_street_number', 'addr_street', 'addr_city']


def recs(split, country):
    if split == 'train':
        s1 = pl.read_parquet(f'{W}/blocks/norm/s1.parquet', columns=cols + ['country']).filter(pl.col('country') == country)
        v = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=cols + ['country']).filter(pl.col('country') == country) for t in ('s2', 's3')])
    else:
        s1 = pl.read_parquet(f'{W}/blocks/norm/t1.parquet', columns=cols + ['country']).filter(pl.col('country') == country)
        v = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=cols + ['country']).filter(pl.col('country') == country) for t in ('t2', 't3')])
    tok = lambda df: df.with_columns(pl.col('name_core').fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element().str.len_chars() > 0)).list.unique().alias('tok'))
    return tok(s1), tok(v)


def cat_vocab(s1, v, min_share=0.001):
    a = s1.select(pl.col('tok').explode().alias('w')).group_by('w').len().rename({'len': 'n1'})
    b = v.select(pl.col('tok').explode().alias('w')).group_by('w').len().rename({'len': 'n2'})
    x = a.join(b, on='w', how='left').fill_null(0).with_columns(((pl.col('n2') / v.height) / (pl.col('n1') / s1.height)).alias('ratio'))
    x = x.filter((pl.col('n1') >= min_share * s1.height) & pl.col('ratio').is_between(0.5, 2.0) & (pl.col('w').str.len_chars() >= 3))
    return set(x['w'].to_list())


def r3_flags(pairs, s1, v, CAT):
    a = s1.select(pl.col('entity_id').alias('s1_id'), pl.col('tok').alias('t1'), pl.col('addr_street_number').alias('n1'), pl.col('addr_street').alias('st1'), pl.col('addr_city').alias('ci1'))
    b = v.select(pl.col('entity_id').alias('cand_id'), pl.col('tok').alias('t2'), pl.col('addr_street_number').alias('n2'), pl.col('addr_street').alias('st2'), pl.col('addr_city').alias('ci2'))
    d = pairs.join(a, on='s1_id', how='left').join(b, on='cand_id', how='left')
    d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'),
                       ((pl.col('st1') == pl.col('st2')) & (pl.col('ci1') == pl.col('ci2')) & (pl.col('n1') == pl.col('n2'))).fill_null(False).alias('same_addr'))
    d = d.with_columns((pl.col('same_addr') & (pl.col('add').list.len() == 1) & (pl.col('drop').list.len() == 1)
                        & pl.col('add').list.first().is_in(list(CAT)) & pl.col('drop').list.first().is_in(list(CAT))).fill_null(False).alias('cand_r3'))
    sim = np.zeros(d.height)
    idx = np.flatnonzero(d['cand_r3'].to_numpy())
    if len(idx):
        aw = d['add'].list.first().to_numpy()[idx]; dw = d['drop'].list.first().to_numpy()[idx]
        sim[idx] = [fuzz.ratio(x or '', y or '') for x, y in zip(aw, dw)]
    return d.with_columns((pl.col('cand_r3') & pl.Series(sim < 60)).alias('R3')).select('s1_id', 'cand_id', 'R3', 'same_addr')


def removal_effect(ev, d, sel, flag, tag):
    m = sel & flag
    f0 = float(ev.score_mask(sel).mean()); f1 = float(ev.score_mask(sel & ~flag).mean())
    y = ev.y == 1
    print(f'  {tag:48s} selected R3 hits {int(m.sum()):6,d} true {y[m].mean() if m.sum() else 0:.3f} | all-candidate R3 cell {int(flag.sum()):7,d} true {y[flag].mean() if flag.sum() else 0:.3f} | remove -> dF {f1 - f0:+.5f}', flush=True)


# ---------------- India rehearsal (unseen country) and US OOF (in-country), same recipe
for country, split in (() if os.environ.get('SKIP_REH') else (('india', 'india'), ('us', 'us'))):
    s1, v = recs('train', country); CAT = cat_vocab(s1, v)
    print(f'\n== {country}: CAT vocab {len(CAT)} (e.g. {sorted(CAT)[:12]}) [{time.time()-t0:.0f}s]', flush=True)
    d = I.load(split)
    fl = r3_flags(d.select('s1_id', 'cand_id'), s1, v, CAT)
    assert fl.height == d.height
    flag = fl['R3'].to_numpy()
    ev = I.evaluator(d)
    for col in ('p_blend', 'p_q35'):
        p = d[col].to_numpy().astype(np.float64)
        sel, _ = ev.decode(p)
        removal_effect(ev, d, sel, flag, f'{country} {col} S1-centric')
        pu = E2.u1(d, col, 0.5); su, _ = ev.decode(pu); su &= I.vendor_rule(ev, pu, 0.7, 0.3, is2=d['is2'].to_numpy())
        removal_effect(ev, d, su, flag, f'{country} {col} + U1 + veto')
    del d, fl, ev

# ---------------- F6 HOLD (in-domain), F6 rule, P2 eb
import p2_f6plus as p2
V = pl.read_parquet(f'{W}/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet')
E = p2.Evaluator(V)
s1map = pl.read_parquet(f'{W}/agents/r2/usin_combo/work/f6_map_s1.parquet').select(pl.col('di').cast(pl.Int64), pl.col('entity_id').alias('s1_id'), 'country')
pool = pl.read_parquet(f'{W}/agents/r2/usin_combo/work/f6_map_pool.parquet').select(pl.col('qi').cast(pl.Int64), pl.col('entity_id').alias('cand_id'))
D0 = p2.decide_m(E.Vx, 0.5, 0.3).with_columns(pl.col('qi').cast(pl.Int64), pl.col('di').cast(pl.Int64)).join(s1map, on='di').join(pool, on='qi')
r0 = E.evaluate_D(D0.select('qi', 'di', 'label', 'grp'))
for country, C in (('india', 'India'), ('us', 'US')):
    s1, v = recs('train', country); CAT = cat_vocab(s1, v)
    x = D0.filter(pl.col('country') == C)
    fl = r3_flags(x.select('s1_id', 'cand_id'), s1, v, CAT)
    x = x.join(fl, on=['s1_id', 'cand_id'], how='left')
    hit = x.filter('R3')
    D1 = D0.join(hit.select('qi', 'di'), on=['qi', 'di'], how='anti')
    r1 = E.evaluate_D(D1.select('qi', 'di', 'label', 'grp'))
    print(f'  F6 HOLD {C:6s} selected R3 hits {hit.height:6,d} true {hit["label"].mean() if hit.height else 0:.3f} | remove -> dF TUNE {r1[("TUNE", C)] - r0[("TUNE", C)]:+.5f} REPORT {r1[("REPORT", C)] - r0[("REPORT", C)]:+.5f}', flush=True)

# ---------------- France (label-free): same construction, counts on each system's selections
s1, v = recs('test', 'france'); CAT = cat_vocab(s1, v)
print(f'\n== france: CAT vocab {len(CAT)} (e.g. {sorted(CAT)[:15]})', flush=True)
for nm, f in (('F6', f'{W}/heur/sel_F6.parquet'), ('v3blend', f'{W}/heur/sel_v3_blend.parquet'), ('v3u', f'{P}/sel/fr_v3u.parquet'), ('v3u_f6op', f'{P}/sel/fr_v3u_f6op.parquet')):
    sel = pl.read_parquet(f).select('s1_id', 'cand_id')
    fl = r3_flags(sel, s1, v, CAT)
    print(f'  France {nm:9s}: selected {sel.height:,}; R3 hits (this construction) {int(fl["R3"].sum()):,}; same-address pairs {int(fl["same_addr"].sum()):,}', flush=True)
    fl.filter('R3').select('s1_id', 'cand_id').write_parquet(f'{P}/data/fr_r3_{nm}.parquet')
print(f'done [{time.time()-t0:.0f}s]')
