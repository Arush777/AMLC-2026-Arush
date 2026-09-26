"""CE-alone quality per country on the 300k LOCO universe rows (exp26/ce_loco, box).
For one cross-encoder (trained on TRAIN_COUNTRY only, on S1 outside the universe): pair AUC of the logit on every
stock-candidate row of each country, and a single-score decode (predict every candidate with score > t) scored with the
challenge macro F0.5 per S1 (F = 5 tp / (4 k + n); empty/empty = 1) over all universe S1 of the country, t chosen on the
TRAIN_COUNTRY rows and applied unchanged to the other country (the oracle t of the other country is shown as a
diagnostic only). The same numbers for sim_e5_full (stock e5 cosine) are given as the no-CE reference.
Usage: ce_loco_alone.py TAG TRAIN_COUNTRY OUT_JSON SCORES.parquet [...]"""
import sys, json, glob, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
tag, trc, out_json, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
O = '/data/amlc/exp26/ce_loco'
u = pl.read_parquet(f'{O}/universe_rows.parquet')
sc = pl.concat([pl.read_parquet(f) for f in files]).unique(['s1_id', 'cand_id'])
u = u.join(sc, on=['s1_id', 'cand_id'], how='left')
assert u['ce_logit'].null_count() == 0, f'{u["ce_logit"].null_count()} universe rows without a CE score'
gt = pl.read_parquet('/data/amlc/parquet/gt.parquet'); gt = gt.rename({gt.columns[0]: 's1_id', gt.columns[1]: 'm'})
if gt.schema['m'] == pl.Utf8: gt = gt.with_columns(pl.col('m').fill_null('').str.split(','))
gt = gt.with_columns(pl.col('m').list.eval(pl.element().str.strip_chars()).list.eval(pl.element().filter(pl.element().str.len_chars() > 0)).list.len().alias('n')).select('s1_id', 'n')
s1 = pl.read_parquet(f'{O}/universe_s1.parquet').join(gt, on='s1_id', how='left').with_columns(pl.col('n').fill_null(0))
def macro(df, col, t, C):
    k = df.filter(pl.col(col) > t).group_by('s1_id').agg(pl.len().alias('k'), pl.col('label').sum().alias('tp'))
    e = s1.filter(pl.col('C') == C).join(k, on='s1_id', how='left').with_columns(pl.col('k').fill_null(0), pl.col('tp').fill_null(0))
    f = pl.when((pl.col('n') == 0) & (pl.col('k') == 0)).then(1.0).when((pl.col('n') == 0) | (pl.col('k') == 0)).then(0.0) \
          .otherwise(5 * pl.col('tp') / (4 * pl.col('k') + pl.col('n')))
    return float(e.select(f.mean()).item())
res = {'tag': tag, 'train_country': trc, 'rows': {}, 'auc': {}, 'f05': {}}
other = 'India' if trc == 'US' else 'US'
for col in ('ce_logit', 'sim_e5_full'):
    grid = np.linspace(-6.0, 10.0, 65) if col == 'ce_logit' else np.linspace(0.80, 0.97, 35)
    per = {}
    for C in (trc, other):
        d = u.filter(pl.col('country') == C); res['rows'][C] = d.height
        res['auc'][f'{col}/{C}'] = round(float(roc_auc_score(d['label'].to_numpy(), d[col].to_numpy())), 5)
        per[C] = (d, [macro(d, col, t, C) for t in grid])
    ib = int(np.argmax(per[trc][1])); t = float(grid[ib]); io = int(np.argmax(per[other][1]))
    res['f05'][col] = {'t_from_train_country': round(t, 4), f'{trc} (t tuned here)': round(per[trc][1][ib], 5),
                       f'{other} (held out, same t)': round(per[other][1][ib], 5),
                       f'{other} oracle t (diagnostic)': [round(float(grid[io]), 4), round(per[other][1][io], 5)]}
print(json.dumps(res, indent=1)); json.dump(res, open(out_json, 'w'), indent=1)
