"""EXP7: trap test of the planner's France FILL rule on labelled analogs, judged on the pairs the rule would ADD.
FILL (France): vendor at the S1's exact address (street, city, house number equal), added name-core words only from a noise list
({et, fils, and, associes, cie, services}), >= 1 added, <= 1 dropped; selected by our model, rejected by F6, vendor unused by F6.
Noise lists for US / India are label-free: a single added word whose decoy-signature rate (same street, house number shifted by
3..21) is <= the rate of identical-name same-street pairs (the construction behind the France list).
(a) F6 HOLD overlap O (usin_combo): FILL-pattern pairs accepted by our model (CE / LLM decoder), rejected by F6, vendor unused by
    F6 -> precision on visible pairs + dF (usin_combo 'spread' estimator at test exposure, and 'lin').
(b) India rehearsal: FILL-pattern candidate pairs REJECTED by the blend decoder, vendor unused -> precision + dF if added;
    also the two-system version: selected by the no-LLM / q35 member, rejected by the blend."""
import sys, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I
t0 = time.time(); W = I.W
SIG = [3, 4, 5, 7, 9, 11, 13, 15, 17, 19, 21]
cols = ['entity_id', 'name_core', 'addr_street_number', 'addr_street', 'addr_city']
S1T = pl.read_parquet(f'{W}/blocks/norm/s1.parquet', columns=cols)
VT = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=cols) for t in ('s2', 's3')])
tok = lambda c: pl.col(c).fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element() != ''))
num = lambda c: pl.col(c).fill_null('').str.extract(r'(\d+)', 1).cast(pl.Int64, strict=False)


def describe(pairs):
    a = S1T.select(pl.col('entity_id').alias('s1_id'), tok('name_core').alias('t1'), pl.col('addr_street_number').alias('n1'), pl.col('addr_street').alias('st1'), pl.col('addr_city').alias('ci1'))
    b = VT.select(pl.col('entity_id').alias('cand_id'), tok('name_core').alias('t2'), pl.col('addr_street_number').alias('n2'), pl.col('addr_street').alias('st2'), pl.col('addr_city').alias('ci2'))
    d = pairs.join(a, on='s1_id', how='left').join(b, on='cand_id', how='left')
    d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'),
                       ((pl.col('st1') == pl.col('st2')) & (pl.col('ci1') == pl.col('ci2')) & (pl.col('st1').fill_null('') != '')).fill_null(False).alias('same_st'),
                       (num('n2') - num('n1')).abs().alias('dnum'))
    return d.with_columns((pl.col('same_st') & (pl.col('n1') == pl.col('n2'))).fill_null(False).alias('same_addr'),
                          pl.col('add').list.len().alias('n_add'), pl.col('drop').list.len().alias('n_drop'))


def noise_list(D, min_n=300):
    x = D.filter(pl.col('same_st') & pl.col('dnum').is_not_null())
    base = x.filter((pl.col('n_add') == 0) & (pl.col('n_drop') == 0))
    r0 = float(base['dnum'].is_in(SIG).mean())
    y = x.filter((pl.col('n_add') == 1) & (pl.col('n_drop') <= 1)).with_columns(pl.col('add').list.first().alias('w'))
    g = y.group_by('w').agg(pl.len().alias('n'), pl.col('dnum').is_in(SIG).mean().alias('sig'), (pl.col('dnum') == 0).mean().alias('same')).filter(
        (pl.col('n') >= min_n) & (pl.col('w').str.len_chars() >= 2)).sort('n', descending=True)
    noise = g.filter(pl.col('sig') <= r0)
    return set(noise['w'].to_list()), r0, g


def fill_flag(D, NOISE):
    return (pl.col('same_addr') & (pl.col('n_add') >= 1) & (pl.col('n_drop') <= 1) & pl.col('add').list.eval(pl.element().is_in(list(NOISE))).list.all()).fill_null(False)


# ---------------- (b) India rehearsal
d = I.load('india')
D = describe(d.select('s1_id', 'cand_id'))
NOISE_IN, r0, g = noise_list(D)
print(f'India noise list (label-free; baseline decoy-signature rate {r0:.4f}): {sorted(NOISE_IN)}', flush=True)
print(g.head(25), flush=True)
ev = I.evaluator(d)
flag = D.with_columns(fill_flag(D, NOISE_IN).alias('f'))['f'].to_numpy()
y = ev.y == 1
pb = d['p_blend'].to_numpy().astype(np.float64)
sb, _ = ev.decode(pb); f0 = float(ev.score_mask(sb).mean())
sq, _ = ev.decode(d['p_q35'].to_numpy().astype(np.float64)); sn, _ = ev.decode(d['p_nollm'].to_numpy().astype(np.float64))
taken = np.zeros(int(ev.cand_codes.max()) + 1, bool); taken[ev.cand_codes[sb]] = True
print(f'\n(b) India rehearsal: FILL-pattern candidate pairs {int(flag.sum()):,} (true {y[flag].mean():.3f}); selected by blend {int((flag & sb).sum()):,} (true {y[flag & sb].mean():.3f})', flush=True)
for tag, cond in (('rejected by blend (any)', np.ones_like(sb)), ('selected by no-LLM, rejected by blend', sn), ('selected by q35, rejected by blend', sq)):
    add = flag & ~sb & cond & ~taken[ev.cand_codes]
    add = I.H.one_parent_mask(add, ev.cand_codes, pb)
    f1 = float(ev.score_mask(sb | add).mean())
    print(f'   {tag:40s}: adds {int(add.sum()):6,d} precision {y[add].mean() if add.sum() else 0:.3f} | dF if added {f1 - f0:+.5f}', flush=True)

# ---------------- (a) F6 HOLD overlap O
UW = '/home/arush/amlc_ws/agents/r2/usin_combo/work'
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import estimates, W_D_TEST
T = pl.read_parquet(f'{UW}/O_pairs.parquet')
O = pl.read_parquet(f'{UW}/O_s1.parquet')
W_O = {'US': 1323633 / 132363, 'India': 883188 / 88319}
dus = I.load('us')
NOISE_US, r0u, gu = noise_list(describe(dus.select('s1_id', 'cand_id')))
del dus
print(f'\nUS noise list (label-free; baseline {r0u:.4f}): {sorted(NOISE_US)}', flush=True)
print(gu.head(25), flush=True)
TD = describe(T.select('s1_id', 'cand_id'))
T = T.with_columns(pl.Series('fill_us', TD.with_columns(fill_flag(TD, NOISE_US).alias('f'))['f']), pl.Series('fill_in', TD.with_columns(fill_flag(TD, NOISE_IN).alias('f'))['f']))
T = T.with_columns(pl.when(pl.col('country') == 'US').then(pl.col('fill_us')).otherwise(pl.col('fill_in')).alias('fill'))


def score(sel_col):
    a = T.filter(pl.col(sel_col)).group_by('s1_id').agg((pl.col('kind') == 'tp').sum().alias('tp'), (pl.col('kind') == 'xd').sum().alias('xd'), (pl.col('kind') == 'xo').sum().alias('xo'))
    P = O.join(a, on='s1_id', how='left').fill_null(0).sort('s1_id')
    out = {}
    for c in ('US', 'India'):
        m = (P['country'] == c).to_numpy()
        out[c] = estimates(P['tp'].to_numpy()[m], P['xd'].to_numpy()[m], P['xo'].to_numpy()[m], P['n'].to_numpy()[m], W_O[c], W_D_TEST)
    return out


B = score('sel_f6')
print(f'\n(a) F6 HOLD overlap O ({O.height:,} S1): FILL-pattern pairs {T["fill"].sum():,}; selected by F6 {T.filter(pl.col("fill") & pl.col("sel_f6")).height:,} '
      f'(visible true {T.filter(pl.col("fill") & pl.col("sel_f6") & (pl.col("kind") != "unobs"))["kind"].eq("tp").mean():.3f})', flush=True)
for oc in ('sel_ce', 'sel_llm'):
    A = T.filter(pl.col('fill') & pl.col(oc) & ~pl.col('sel_f6') & pl.col('f6_owner').is_null())
    A = A.sort('p_ce', descending=True).unique('cand_id', keep='first')
    T2 = T.join(A.select('s1_id', 'cand_id', pl.lit(True).alias('_a')), on=['s1_id', 'cand_id'], how='left').with_columns((pl.col('sel_f6') | pl.col('_a').fill_null(False)).alias('new'))
    T, T_old = T2.drop('_a'), T
    S = score('new')
    vis = A.filter(pl.col('kind') != 'unobs')
    print(f'   ours={oc}: adds {A.height:,} (visible {vis.height:,}, precision {vis["kind"].eq("tp").mean() if vis.height else 0:.3f}; by country {dict(A.group_by("country").len().iter_rows())})', flush=True)
    for c in ('US', 'India'):
        print(f'      {c:6s} dF spread {(S[c]["spread"] - B[c]["spread"]).mean():+.5f} | lin {(S[c]["lin"] - B[c]["lin"]).mean():+.5f} | unw {(S[c]["unw"] - B[c]["unw"]).mean():+.5f}', flush=True)
    T = T.drop('new')
print(f'done [{time.time()-t0:.0f}s]')
