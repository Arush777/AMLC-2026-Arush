"""Loss decomposition ("gain if this error class were fixed") for labelled OOF-style decisions.
Sets: (1) v2 France-route OOF on US/IN (in-distribution), (2) India proxy q35 (unseen country, US-trained)."""
import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, numpy as np, sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/ideas/candidates_scratch')
from decode_np import decode_arrays
H = '/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(80)
def vi(c): return pl.col(c).str.slice(1, 1).cast(pl.Int64) * 10_000_000_000 + pl.col(c).str.slice(3).cast(pl.Int64)
def s1i(c): return pl.col(c).str.slice(3).cast(pl.Int64)
# vendor attributes (train)
if not os.path.exists(f'{W}/ven_train_attr.parquet'):
    s1 = pl.read_parquet(f'{H}/blocks/norm/s1.parquet', columns=['entity_id', 'country', 'name_core', 'addr_street', 'addr_street_number', 'addr_city'])
    kc = s1.group_by('country', 'name_core').len().rename({'len': 'k_core'})
    vs = pl.concat([pl.read_parquet(f'{H}/blocks/norm/{t}.parquet', columns=['entity_id', 'country', 'name_core', 'raw_address', 'addr_street', 'addr_street_number', 'addr_city']) for t in ('s2', 's3')])
    vs = vs.join(kc, on=['country', 'name_core'], how='left').with_columns(pl.col('k_core').fill_null(0), (pl.col('raw_address').fill_null('').str.strip_chars() == '').alias('noaddr'))
    gt = pl.read_parquet(f'{H}/f2/data/pairs.parquet').select(v=vi('b'), s1true=s1i('a'))
    vs = vs.select(v=vi('entity_id'), country='country', noaddr='noaddr', k_core='k_core', v_core='name_core', v_st='addr_street', v_num='addr_street_number', v_city='addr_city').join(gt, on='v', how='left')
    vs.write_parquet(f'{W}/ven_train_attr.parquet')
    s1.select(s1=s1i('entity_id'), s_core='name_core', s_st='addr_street', s_num='addr_street_number', s_city='addr_city').write_parquet(f'{W}/s1_train_attr.parquet')
VA = pl.read_parquet(f'{W}/ven_train_attr.parquet'); SA = pl.read_parquet(f'{W}/s1_train_attr.parquet')
GT = pl.read_parquet(f'{H}/f2/data/pairs.parquet').select(s1=s1i('a'), v=vi('b'))

def decompose(rows, tag):
    """rows: s1, v, label, sel (bool). The S1 universe = unique s1 in rows. GT pairs outside rows = blocking misses."""
    S = rows.select('s1').unique()
    gt = GT.join(S, on='s1').with_columns(pl.lit(1).alias('istrue'))
    allp = rows.select('s1', 'v', 'sel', pl.lit(True).alias('incand')).join(gt, on=['s1', 'v'], how='full', coalesce=True)
    allp = allp.with_columns(pl.col('sel').fill_null(False), pl.col('incand').fill_null(False), pl.col('istrue').fill_null(0))
    allp = allp.filter(pl.col('sel') | (pl.col('istrue') == 1))
    allp = allp.join(VA.select('v', 'noaddr', 'k_core', 's1true', 'v_core', 'v_st', 'v_num', 'v_city'), on='v', how='left').join(SA, on='s1', how='left')
    same_st = (pl.col('v_st') == pl.col('s_st')) & (pl.col('v_city') == pl.col('s_city')) & (pl.col('s_st') != '')
    allp = allp.with_columns(
        pl.when((pl.col('istrue') == 1) & ~pl.col('sel') & ~pl.col('incand')).then(pl.lit('FN_block'))
        .when((pl.col('istrue') == 1) & ~pl.col('sel') & pl.col('noaddr') & (pl.col('k_core') >= 2)).then(pl.lit('FN_pool_1/k'))
        .when((pl.col('istrue') == 1) & ~pl.col('sel') & pl.col('noaddr')).then(pl.lit('FN_noaddr_unique'))
        .when((pl.col('istrue') == 1) & ~pl.col('sel')).then(pl.lit('FN_other'))
        .when((pl.col('istrue') == 0) & pl.col('sel') & pl.col('s1true').is_not_null()).then(pl.lit('FP_wrong_parent'))
        .when((pl.col('istrue') == 0) & pl.col('sel') & same_st.fill_null(False) & (pl.col('v_num') != pl.col('s_num')).fill_null(False)).then(pl.lit('FP_decoy_numshift'))
        .when((pl.col('istrue') == 0) & pl.col('sel')).then(pl.lit('FP_decoy_other'))
        .otherwise(pl.lit('TP')).alias('cls'))
    per = allp.group_by('s1').agg(t=(pl.col('istrue') == 1).sum(), n=pl.col('sel').sum(), m=(pl.col('sel') & (pl.col('istrue') == 1)).sum(),
                                  *[(pl.col('cls') == c).sum().alias(c) for c in ['FN_block', 'FN_pool_1/k', 'FN_noaddr_unique', 'FN_other', 'FP_wrong_parent', 'FP_decoy_numshift', 'FP_decoy_other']])
    per = S.join(per, on='s1', how='left').fill_null(0)
    def F(m, n, t):
        return np.where(t == 0, (n == 0).astype(float), np.where(m == 0, 0.0, 1.25 * m / np.maximum(n + 0.25 * t, 1e-9)))
    m, n, t = per['m'].to_numpy().astype(float), per['n'].to_numpy().astype(float), per['t'].to_numpy().astype(float)
    f0 = F(m, n, t); N = len(f0)
    out = [('F0.5 (macro)', f0.mean(), None, None)]
    tot_fn = 0
    for c in ['FN_block', 'FN_pool_1/k', 'FN_noaddr_unique', 'FN_other']:
        x = per[c].to_numpy().astype(float); g = (F(m + x, n + x, t) - f0).mean(); out.append((c, g, int(x.sum()), int(((x > 0) & (n == 0)).sum())))
    for c in ['FP_wrong_parent', 'FP_decoy_numshift', 'FP_decoy_other']:
        x = per[c].to_numpy().astype(float); g = (F(m, n - x, t) - f0).mean(); out.append((c, g, int(x.sum()), int(((x > 0) & (t == 0)).sum())))
    # S1-level emptiness errors
    e_fp = ((t == 0) & (n > 0)); e_fn = ((t > 0) & (n == 0))
    out.append(('S1 true-empty but predicted (loss share)', (1 - f0)[e_fp].sum() / N, int(e_fp.sum()), None))
    out.append(('S1 non-empty but predicted empty (loss share)', (1 - f0)[e_fn].sum() / N, int(e_fn.sum()), None))
    # all FN fixed / all FP fixed
    fn_all = sum(per[c].to_numpy() for c in ['FN_block', 'FN_pool_1/k', 'FN_noaddr_unique', 'FN_other']).astype(float)
    fp_all = sum(per[c].to_numpy() for c in ['FP_wrong_parent', 'FP_decoy_numshift', 'FP_decoy_other']).astype(float)
    out.append(('ALL FN fixed', (F(m + fn_all, n + fn_all, t) - f0).mean(), int(fn_all.sum()), None))
    out.append(('ALL FP fixed', (F(m, n - fp_all, t) - f0).mean(), int(fp_all.sum()), None))
    print(f'\n=== {tag}: N_S1={N:,}, loss={1 - f0.mean():.5f}, true/S1 {t.mean():.3f}, pred/S1 {n.mean():.3f}, empty true {(t==0).mean():.4f} pred {(n==0).mean():.4f}')
    for name, g, cnt, extra in out:
        print(f'  {name:48s} {g:+.5f}  pairs={cnt}  {"" if extra is None else "(S1 all-wrong: "+str(extra)+")"}')
    return per

if __name__ == '__main__':
    # (1) v2 OOF, US/IN in-distribution
    o = pl.read_parquet(f'{H}/fv2/runs/v2/oof.parquet', columns=['s1_id', 'cand_id', 'label', 'cal'])
    o = o.with_columns(s1=s1i('s1_id'), v=vi('cand_id'))
    codes, uniq = np.unique(o['s1'].to_numpy(), return_inverse=True)
    r = decode_arrays(uniq, o['cal'].to_numpy().astype(np.float64), n_jobs=8)
    o = o.with_columns(sel=pl.Series(r.selected))
    o = o.with_columns(best=pl.col('cal').rank('ordinal', descending=True).over(pl.when(pl.col('sel')).then(pl.col('v'))))
    o = o.with_columns(sel=pl.col('sel') & (pl.col('best') == 1))
    cty = pl.read_parquet(f'{W}/../../../ideas/candidates_scratch/s1_country_int.parquet') if False else pl.read_parquet('/home/arush/amlc_ws/agents/ideas/candidates_scratch/s1_country_int.parquet')
    o = o.join(cty, on='s1', how='left')
    for c in ['us', 'india']:
        decompose(o.filter(pl.col('country') == c).select('s1', 'v', 'label', 'sel'), f'v2 OOF {c} (in-distribution, train decoy density)')
    # (2) India proxy q35 (US-trained, unseen country)
    q = pl.read_parquet('/home/arush/amlc_ws/agents/ideas/candidates_scratch/proxy_oof_q35.parquet').rename({'sel2': 'sel'})
    decompose(q.select('s1', 'v', 'label', 'sel'), 'India proxy q35 (US-trained -> India)')
