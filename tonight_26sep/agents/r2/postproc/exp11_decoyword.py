"""EXP11: 'decoy-only word added' rule at ANY address (R1 requires a same-street number shift). Label-free decoy vocabularies by the
decoy-signature method (added word whose shift rate >> identical-name baseline and >= 0.3). Judged on SELECTED pairs:
India rehearsal (blend, U1+veto) and F6 HOLD; then France counts on F6 / v3u selections (France decoy list = the team's DECOY set)."""
import sys, numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I, exp2_lib as E2
exec(open('/home/arush/amlc_ws/agents/r2/postproc/exp7_fill.py').read().split('# ---------------- (b) India rehearsal')[0])
def decoy_list(D, min_n=300, thr=0.3):
    x = D.filter(pl.col('same_st') & pl.col('dnum').is_not_null())
    y = x.filter((pl.col('n_add') == 1) & (pl.col('n_drop') <= 1)).with_columns(pl.col('add').list.first().alias('w'))
    g = y.group_by('w').agg(pl.len().alias('n'), pl.col('dnum').is_in(SIG).mean().alias('sig')).filter((pl.col('n') >= min_n) & (pl.col('sig') >= thr))
    return set(g['w'].to_list())
def flag_dw(D, DW):
    return ((pl.col('n_add') >= 1) & pl.col('add').list.eval(pl.element().is_in(list(DW))).list.any()).fill_null(False)
d = I.load('india'); D = describe(d.select('s1_id', 'cand_id')); DW = decoy_list(D)
print('India decoy words (label-free):', sorted(DW))
ev = I.evaluator(d); y = ev.y == 1
f = D.with_columns(flag_dw(D, DW).alias('f'), pl.col('same_addr').alias('sa'))
fl = f['f'].to_numpy(); sa = f['sa'].to_numpy()
p = d['p_blend'].to_numpy().astype(np.float64); sb, _ = ev.decode(p); f0 = float(ev.score_mask(sb).mean())
pu = E2.u1(d, 'p_blend', 0.5); su, _ = ev.decode(pu); su &= I.vendor_rule(ev, pu, 0.7, 0.3, is2=d['is2'].to_numpy()); fu = float(ev.score_mask(su).mean())
for nm, s, fb in (('blend', sb, f0), ('U1+veto', su, fu)):
    for tag, m in (('any address', fl), ('same address', fl & sa), ('not same address', fl & ~sa)):
        h = s & m
        print(f'  India {nm:8s} decoy-word added, {tag:17s}: selected {int(h.sum()):5,d} true {y[h].mean() if h.sum() else 0:.3f} | remove -> dF {float(ev.score_mask(s & ~m).mean()) - fb:+.5f}', flush=True)
# France counts
DEC = {'international', 'participations', 'holding', 'distribution', 'snc'}
cols2 = ['entity_id', 'name_core', 'addr_street_number', 'addr_street', 'addr_city']
S1F = pl.read_parquet(f'{W}/blocks/norm/t1.parquet', columns=cols2 + ['country']).filter(pl.col('country') == 'france').drop('country')
VF = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=cols2 + ['country']).filter(pl.col('country') == 'france').drop('country') for t in ('t2', 't3')])
S1T, VT = S1F, VF
for nm, fpath in (('F6', f'{W}/heur/sel_F6.parquet'), ('v3u', f'{I.P}/sel/fr_v3u.parquet'), ('v3u_f6op', f'{I.P}/sel/fr_v3u_f6op.parquet')):
    s = pl.read_parquet(fpath).select('s1_id', 'cand_id'); Dx = describe(s).with_columns(flag_dw(None, DEC).alias('f'))
    print(f'  France {nm:9s}: selected pairs with a DECOY word added: {int(Dx["f"].sum()):,} (same address {int((Dx["f"] & Dx["same_addr"]).sum()):,})', flush=True)
