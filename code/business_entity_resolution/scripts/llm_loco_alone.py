"""exp26/llm_ce: cross-encoder-alone LOCO quality, LLM CE vs bge CEs on the SAME rows.
Rows = the direction's filter (models/loco_dense_<HOLDOUT>/oof.parquet cal > 1e-3: source-only stock LOCO model), labels and
countries from exp26/ce_loco/universe_rows.parquet (300k universe). For each scorer (all trained on SOURCE only): pair AUC per
country on these rows, and a single-score decode (predict every scored candidate with score > t; rows outside the filter are
never predicted) scored with the challenge macro F0.5 per S1 over ALL universe S1 of the country (empty/empty = 1), t tuned on
the SOURCE country and applied unchanged to HOLDOUT (oracle t on HOLDOUT shown as a diagnostic only).
Usage: llm_loco_alone.py HOLDOUT OUT_JSON name=glob [name=glob ...]   (score files with s1_id, cand_id and llm_logit or ce_logit)"""
import sys, glob, json, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
R = '/data/amlc'; ho, out_json, specs = sys.argv[1], sys.argv[2], sys.argv[3:]; src = 'US' if ho == 'India' else 'India'
keep = pl.scan_parquet(f'{R}/models/loco_dense_{ho}/oof.parquet').filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id').collect()
u = pl.read_parquet(f'{R}/exp26/ce_loco/universe_rows.parquet').join(keep, on=['s1_id', 'cand_id'], how='semi')
cols = ['sim_e5_full']
for sp in specs:
    name, g = sp.split('=', 1); fs = sorted(glob.glob(g)); assert fs, g
    sc = pl.concat([pl.read_parquet(f) for f in fs]).unique(['s1_id', 'cand_id'])
    sc = sc.rename({[c for c in sc.columns if c.endswith('logit')][0]: name}).select('s1_id', 'cand_id', name)
    u = u.join(sc, on=['s1_id', 'cand_id'], how='left'); cols.append(name)
    print(name, len(fs), 'files; filter rows without score:', u[name].null_count(), flush=True)
u = u.drop_nulls(cols)
gt = pl.read_parquet(f'{R}/parquet/gt.parquet'); gt = gt.rename({gt.columns[0]: 's1_id', gt.columns[1]: 'm'})
if gt.schema['m'] == pl.Utf8: gt = gt.with_columns(pl.col('m').fill_null('').str.split(','))
gt = gt.with_columns(pl.col('m').list.eval(pl.element().str.strip_chars()).list.eval(pl.element().filter(pl.element().str.len_chars() > 0)).list.len().alias('n')).select('s1_id', 'n')
s1 = pl.read_parquet(f'{R}/exp26/ce_loco/universe_s1.parquet').join(gt, on='s1_id', how='left').with_columns(pl.col('n').fill_null(0))
def macro(df, col, t, C):
    k = df.filter(pl.col(col) > t).group_by('s1_id').agg(pl.len().alias('k'), pl.col('label').sum().alias('tp'))
    e = s1.filter(pl.col('C') == C).join(k, on='s1_id', how='left').with_columns(pl.col('k').fill_null(0), pl.col('tp').fill_null(0))
    f = pl.when((pl.col('n') == 0) & (pl.col('k') == 0)).then(1.0).when((pl.col('n') == 0) | (pl.col('k') == 0)).then(0.0) \
          .otherwise(5 * pl.col('tp') / (4 * pl.col('k') + pl.col('n')))
    return float(e.select(f.mean()).item())
res = {'holdout': ho, 'source': src, 'rows': {C: u.filter(pl.col('country') == C).height for C in (src, ho)},
       'pos': {C: int(u.filter(pl.col('country') == C)['label'].sum()) for C in (src, ho)}, 'auc': {}, 'f05': {}}
for col in cols:
    grid = np.linspace(0.80, 0.97, 35) if col == 'sim_e5_full' else np.quantile(u[col].to_numpy(), np.linspace(0.30, 0.995, 60))
    per = {}
    for C in (src, ho):
        d = u.filter(pl.col('country') == C)
        res['auc'][f'{col}/{C}'] = round(float(roc_auc_score(d['label'].to_numpy(), d[col].to_numpy())), 5)
        per[C] = [macro(d, col, t, C) for t in grid]
    ib = int(np.argmax(per[src])); io = int(np.argmax(per[ho]))
    res['f05'][col] = {'t_from_source': round(float(grid[ib]), 4), f'{src} (t tuned here)': round(per[src][ib], 5),
                       f'{ho} (held out, same t)': round(per[ho][ib], 5), f'{ho} oracle t (diagnostic)': [round(float(grid[io]), 4), round(per[ho][io], 5)]}
print(json.dumps(res, indent=1)); json.dump(res, open(out_json, 'w'), indent=1)
