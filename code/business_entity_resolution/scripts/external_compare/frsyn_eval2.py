"""French synthetic bench, scored with Anupam's exact metric (his message 25 Sep): macro F0.5 over his 20,000 sampled S1
(18,888 with synthetic records + 1,112 with none, which scored 1.0 in his run and are counted as 1.0 here); per S1
F0.5 = 1.25tp / (1.25tp + 0.25fn + FPw), FPw = lookalike false merges x w_type (raw: 1) + true copy of another sampled S1
x 12.97. Calibrated weights per decoy_type from his table. Only synthetic records (14-char S2-99…/S3-99… ids) are scored."""
import sys, numpy as np, polars as pl
sys.path.insert(0, '/data/amlc/code')
from src.decode import decode_arrays
probs_path, tag = sys.argv[1], sys.argv[2]
W_CAL = {'same_name_other_address': 1.097, 'unrelated': 0.621, 'number_changed': 0.040, 'other_name_same_address': 1.368, 'near_identical': 0.314}
mp = pl.read_parquet('/data/amlc/frsyn/map.parquet').rename({'new_id': 'cand_id'})
truth = mp.filter(pl.col('decoy_type') == 'true').select('cand_id', pl.col('true_source1_entity_id').alias('s1_id'))
S1 = truth.select('s1_id').unique(); T = truth.group_by('s1_id').agg(pl.len().alias('T'))
info = mp.select('cand_id', 'decoy_type')
pp = pl.read_parquet(probs_path)
issyn = lambda c: (pl.col(c).str.slice(3, 2) == '99') & (pl.col(c).str.len_chars() == 14)
def score(sel):
    sel = sel.filter(issyn('cand_id')).join(S1, on='s1_id', how='semi').join(info, on='cand_id', how='left')
    sel = sel.join(truth.rename({'s1_id': 'true_s1'}), on='cand_id', how='left')
    sel = sel.with_columns((pl.col('true_s1') == pl.col('s1_id')).fill_null(False).alias('tp'))
    out = {}
    for mode in ('raw', 'cal'):
        w = pl.when(pl.col('tp')).then(0.0).when(pl.col('decoy_type') == 'true').then(12.97)
        w = w.otherwise(1.0 if mode == 'raw' else pl.col('decoy_type').replace_strict(W_CAL, default=1.0))
        e = sel.with_columns(w.alias('w')).group_by('s1_id').agg(pl.col('tp').sum().alias('tp'), pl.col('w').sum().alias('fpw'))
        e = S1.join(T, on='s1_id').join(e, on='s1_id', how='left').fill_null(0)
        tp, t, fpw = [e[c].to_numpy().astype(float) for c in ('tp', 'T', 'fpw')]
        with np.errstate(invalid='ignore', divide='ignore'):
            f = 1.25 * tp / (1.25 * tp + 0.25 * (t - tp) + fpw)
        f = np.nan_to_num(f)
        out[mode] = (f.sum() + 1112.0) / 20000.0
    n_tp = sel['tp'].sum(); n_pred = sel.height
    return out['raw'], out['cal'], n_tp / max(n_pred, 1), n_tp / truth.height
r = score(pp.filter(pl.col('selected')).select('s1_id', 'cand_id'))
print(f'[{tag}] as selected   : raw {r[0]:.4f}  calibrated {r[1]:.4f}  (pair P {r[2]:.4f} R {r[3]:.4f})', flush=True)
c = np.clip(pp['cal'].to_numpy().astype(np.float64), 1e-6, 1 - 1e-6); lg = np.log(c / (1 - c))
for delta in (0.5, 1.0, 1.5, 2.0, 3.0):
    p = 1 / (1 + np.exp(-(lg + delta)))
    rr = decode_arrays(pp['s1_id'].to_numpy(), p, method='expected_f', n_jobs=8)
    d = pp.select('s1_id', 'cand_id').with_columns(pl.Series('p', p), pl.Series('sel', np.asarray(rr.selected, dtype=bool)))
    s = d.filter(pl.col('sel')).sort('p', descending=True).unique('cand_id', keep='first').select('s1_id', 'cand_id')
    r = score(s)
    print(f'[{tag}] logit shift +{delta:.1f}: raw {r[0]:.4f}  calibrated {r[1]:.4f}  (pair P {r[2]:.4f} R {r[3]:.4f})', flush=True)
