"""EXP4 (India rehearsal): the exact France recipes, incl. the second-opinion analog, with empty-rate / pairs-per-S1 checks.
(a) blend -> U1 x0.5 + veto(0.7,0.3) -> + R4           (France v3u)
(b) analog of v3blend_f6op: primary + second system's own selections with primary p >= 0.3 (vendor unassigned)
    b1: primary q35, second opinion no-LLM (validation agent's M7 setting); b2: primary blend, second opinion q35."""
import sys, time
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/postproc')
import ind as I, exp2_lib as E2
t0 = time.time(); W = I.W


def second(ev, sel, pp, sel2):
    add = sel2 & ~sel & (pp >= 0.3)
    taken = np.zeros(int(ev.cand_codes.max()) + 1, bool); taken[ev.cand_codes[sel]] = True
    add &= ~taken[ev.cand_codes]
    add = I.H.one_parent_mask(add, ev.cand_codes, pp)
    return sel | add


def r4_pairs():
    cols = ['entity_id', 'raw_address', 'name_core']
    s1 = pl.read_parquet(f'{W}/blocks/norm/s1.parquet', columns=cols + ['country']).filter(pl.col('country') == 'india')
    ven = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=cols + ['country']).filter(pl.col('country') == 'india') for t in ('s2', 's3')])
    u = s1.filter(pl.col('name_core').fill_null('') != '').group_by('name_core').agg(pl.col('entity_id').first().alias('s1_id'), pl.len().alias('k')).filter(pl.col('k') == 1)
    return ven.filter(pl.col('raw_address').fill_null('').str.strip_chars() == '').join(u, on='name_core').select('s1_id', pl.col('entity_id').alias('cand_id'))


R4 = r4_pairs()
gt = pl.read_parquet(f'{W}/f2/data/pairs.parquet').rename({'a': 's1_id', 'b': 'cand_id'}).with_columns(pl.lit(1).alias('y'))


def with_r4(ev, d, sel):
    S = d.filter(pl.Series(sel)).select('s1_id', 'cand_id')
    add = R4.join(ev_uni, on='s1_id', how='semi').join(S, on=['s1_id', 'cand_id'], how='anti').join(S.select('cand_id'), on='cand_id', how='anti').unique('cand_id', keep='first')
    per = pl.concat([S, add]).join(gt, on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('y').fill_null(0)).group_by('s1_id').agg(pl.len().alias('k'), pl.col('y').sum().alias('tp'))
    x = pl.DataFrame({'s1_id': ev.s1_uni, 'n': ev.n_true}).join(per, on='s1_id', how='left').fill_null(0)
    k, tp, n = (x[c].to_numpy().astype(float) for c in ('k', 'tp', 'n'))
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(n == 0, (k == 0).astype(float), np.where(k == 0, 0.0, 5 * tp / (4 * k + n))).mean()
    return f, add.height, float((k == 0).mean()), float(k.sum() / len(k))


def show(ev, d, sel, tag, base):
    f = float(ev.score_mask(sel).mean())
    k = np.bincount(ev.s1_codes, weights=sel.astype(float), minlength=ev.E)
    fr4, nadd, empt4, ps4 = with_r4(ev, d, sel)
    st = ev.stats(sel)
    print(f'{tag:44s} F {f:.5f} (d {f - base:+.5f}) FP {st["fp"]:,} /S1 {k.mean():.4f} empty {(k == 0).mean():.4f} | +R4 ({nadd:,} adds) F {fr4:.5f} (d {fr4 - base:+.5f}) empty {empt4:.4f}', flush=True)


d0 = I.load('india')
for tag, d in (('train density', d0), ('test-like decoys', I.orphan_sim(d0))):
    ev = I.evaluator(d); is2 = d['is2'].to_numpy()
    ev_uni = pl.DataFrame({'s1_id': ev.s1_uni})
    tn = (ev.n_true == 0).mean()
    print(f'\n===== {tag}: rows {d.height:,}; true empty rate {tn:.4f}, true pairs/S1 {ev.n_true.mean():.4f}', flush=True)
    pb = d['p_blend'].to_numpy().astype(np.float64); pq = d['p_q35'].to_numpy().astype(np.float64); pn = d['p_nollm'].to_numpy().astype(np.float64)
    sb, _ = ev.decode(pb); base = float(ev.score_mask(sb).mean())
    show(ev, d, sb, '(a) blend base', base)
    pbu = E2.u1(d, 'p_blend', 0.5)
    sbu, _ = ev.decode(pbu); sbu &= I.vendor_rule(ev, pbu, 0.7, 0.3, is2=is2)
    show(ev, d, sbu, '(a) blend + U1 + veto', base)
    sq, _ = ev.decode(pq); sn, _ = ev.decode(pn); qb = float(ev.score_mask(sq).mean())
    show(ev, d, sq, '(b1) q35 base', qb)
    show(ev, d, second(ev, sq, pq, sn), '(b1) q35 + no-LLM 2nd opinion (M7)', qb)
    pqu = E2.u1(d, 'p_q35', 0.5)
    squ, _ = ev.decode(pqu); squ &= I.vendor_rule(ev, pqu, 0.7, 0.3, is2=is2)
    show(ev, d, squ, '(b1) q35 + U1 + veto', qb)
    show(ev, d, second(ev, squ, pqu, sn), '(b1) q35 + U1 + veto + no-LLM 2nd opinion', qb)
    show(ev, d, second(ev, sb, pb, sq), '(b2) blend + q35 2nd opinion', base)
    show(ev, d, second(ev, sbu, pbu, sq), '(b2) blend + U1 + veto + q35 2nd opinion', base)
print(f'done [{time.time()-t0:.0f}s]')
