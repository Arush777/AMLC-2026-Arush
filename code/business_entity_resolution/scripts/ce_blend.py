"""Upweighting check: p = (1-w) * p_fusion + w * p_CE, p_CE = isotonic-calibrated cross-encoder probability.
mode eval: on the held-out OOF (CE isotonic cross-fitted by fold), macro F0.5 over all evaluated S1 for several w,
writes the best w (kept only if it beats w=0 by >= 0.0003). mode apply: fit the CE isotonic on all held-out rows,
blend the test pair_probs with test CE logits for w, decode (expected F0.5 + one parent) -> matching TSV.
Usage: ce_blend.py eval OOF CE_HELDOUT OUT_JSON | ce_blend.py apply OOF CE_HELDOUT W TEST_PROBS CE_TEST_GLOB OUT_TSV"""
import sys, glob, json, numpy as np, polars as pl
sys.path.insert(0, '/data/amlc/code')
from sklearn.isotonic import IsotonicRegression
from src.decode import decode_arrays
R = '/data/amlc'
def decode(d, p):
    r = decode_arrays(d['s1_id'].to_numpy(), p, method='expected_f', n_jobs=16)
    x = d.select('s1_id', 'cand_id').with_columns(pl.Series('p', p), pl.Series('sel', np.asarray(r.selected, dtype=bool)))
    return x.filter(pl.col('sel')).sort('p', descending=True).unique('cand_id', keep='first').select('s1_id', 'cand_id')
mode = sys.argv[1]
oof = pl.read_parquet(sys.argv[2]).join(pl.read_parquet(sys.argv[3]), on=['s1_id', 'cand_id'], how='left')
has = oof['ce_logit'].is_not_null().to_numpy()
if mode == 'eval':
    out_json = sys.argv[4]
    gt = pl.read_parquet(f'{R}/parquet/pairs.parquet').rename({'a': 's1_id', 'b': 'cand_id'})
    S1 = oof.select('s1_id').unique(); T = gt.join(S1, on='s1_id', how='semi').group_by('s1_id').len().rename({'len': 'T'})
    pce = np.full(oof.height, np.nan); fold = oof['fold'].to_numpy(); lg = oof['ce_logit'].to_numpy(); y = oof['label'].to_numpy()
    for k in np.unique(fold):
        trm, tem = has & (fold != k), has & (fold == k)
        pce[tem] = IsotonicRegression(out_of_bounds='clip').fit(lg[trm], y[trm]).predict(lg[tem])
    cal = oof['cal'].to_numpy(); res = {}
    for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7):
        p = np.where(has, (1 - w) * cal + w * np.nan_to_num(pce), cal)
        sel = decode(oof, p).join(gt, on=['s1_id', 'cand_id'], how='left').with_columns(pl.lit(1).alias('one'))
        tp = sel.join(gt.with_columns(pl.lit(1).alias('t')), on=['s1_id', 'cand_id'], how='left').group_by('s1_id').agg(pl.len().alias('P'), pl.col('t').sum().alias('tp'))
        e = S1.join(T, on='s1_id', how='left').join(tp, on='s1_id', how='left').fill_null(0)
        P_, t_, T_ = [e[c].to_numpy().astype(float) for c in ('P', 'tp', 'T')]
        with np.errstate(invalid='ignore', divide='ignore'):
            f = 1.25 * t_ / (1.25 * t_ + 0.25 * (T_ - t_) + (P_ - t_))
        f = np.where((P_ == 0) & (T_ == 0), 1.0, np.where((P_ == 0) | (T_ == 0), 0.0, f))
        res[w] = float(f.mean()); print(f'blend w={w:.1f}: macro F0.5 {res[w]:.5f}', flush=True)
    best = max(res, key=res.get); best = best if res[best] >= res[0.0] + 3e-4 else 0.0
    json.dump({'scores': res, 'best_w': best}, open(out_json, 'w')); print('best w', best, flush=True)
else:
    w, test_probs, ce_glob, out = float(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7]
    iso = IsotonicRegression(out_of_bounds='clip').fit(oof.filter(pl.col('ce_logit').is_not_null())['ce_logit'].to_numpy(), oof.filter(pl.col('ce_logit').is_not_null())['label'].to_numpy())
    tp = pl.read_parquet(test_probs, columns=['s1_id', 'cand_id', 'cal']).join(pl.concat([pl.read_parquet(p) for p in glob.glob(ce_glob)]), on=['s1_id', 'cand_id'], how='left')
    h = tp['ce_logit'].is_not_null().to_numpy(); pce = np.zeros(tp.height); pce[h] = iso.predict(tp['ce_logit'].to_numpy()[h])
    p = np.where(h, (1 - w) * tp['cal'].to_numpy() + w * pce, tp['cal'].to_numpy())
    s = decode(tp, p).with_columns(pl.int_range(pl.len()).over('s1_id').alias('r')).filter(pl.col('r') < 11).drop('r')
    g = s.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
    o = pl.read_parquet(f'{R}/parquet/t1.parquet', columns=['entity_id']).rename({'entity_id': 's1_id'}).join(g, on='s1_id', how='left', maintain_order='left')
    o.with_columns(pl.col('matched_entity_ids').fill_null('')).rename({'s1_id': 'source1_entity_id'}).write_csv(out, separator='\t', quote_style='never')
    print(f'blend w={w} test TSV: {s.height:,} pairs -> {out}', flush=True)
