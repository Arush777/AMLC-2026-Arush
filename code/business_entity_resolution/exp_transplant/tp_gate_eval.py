"""exp26/transplant GATE evaluation on REAL India data (labels used only for scoring):
 (1) LOCO universe (300k S1, stock-e5 candidates): CE-alone pair AUC per country and macro F0.5 with the threshold
     tuned on US rows (exp26/ce_loco/code/ce_loco_alone.py, unchanged) for CE A (US pairs only) and CE B (same rows,
     half transplanted into India vocabulary);
 (2) real India pairs (ce_loco train_pairs_India.parquet, 1.01M, S1 outside the universe, never trained on):
     AUC, logloss, accuracy per forensics cell at the US-tuned threshold, incl. the category-swap sub-cell.
Usage: tp_gate_eval.py   (scores in /data/amlc/exp26/transplant/dl/gate/scores/{A,B})"""
import json, subprocess, sys, glob
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score, log_loss
O = '/data/amlc/exp26/transplant'; D = f'{O}/dl/gate/scores'
res = {}
for tag in ('A', 'B'):
    files = sorted(glob.glob(f'{D}/{tag}/score_part*.parquet'))
    assert len(files) == 8, (tag, files)
    subprocess.run(['/data/venv/bin/python', '/data/amlc/exp26/ce_loco/code/ce_loco_alone.py', f'tp-{tag}', 'US', f'{O}/gate/alone_{tag}.json'] + files,
                   check=True, stdout=subprocess.DEVNULL)
    res[tag] = json.load(open(f'{O}/gate/alone_{tag}.json'))
ref = {k: json.load(open(f'/data/amlc/exp26/ce_loco/alone_{k}.json')) for k in ('base-US', 'base-India', 'm3-US')}
print('== (1) LOCO universe, CE alone (pair AUC; macro F0.5 with the threshold tuned on the TRAIN country)')
print(f"{'model':42s} {'AUC US':>8s} {'AUC IN':>8s} {'F05 US':>8s} {'F05 IN(heldout t)':>18s} {'IN oracle t':>12s}")
def row(name, j, trc):
    f = j['f05']['ce_logit']; oth = 'India' if trc == 'US' else 'US'
    fin = f.get('India (held out, same t)', f.get('India (t tuned here)')); fus = f.get('US (t tuned here)', f.get('US (held out, same t)'))
    orc = f.get('India oracle t (diagnostic)', [None, fin])[1]
    print(f"{name:42s} {j['auc']['ce_logit/US']:8.5f} {j['auc']['ce_logit/India']:8.5f} {fus:8.5f} {fin:18.5f} {orc:12.5f}")
row('ce_loco base-US (reference, other run)', ref['base-US'], 'US')
row('A: US pairs only (this run)', res['A'], 'US')
row('B: US half + US->India transplant half', res['B'], 'US')
row('ce_loco m3-US (bge-reranker-v2-m3, ref)', ref['m3-US'], 'US')
row('ce_loco base-India (India-trained, ceiling)', ref['base-India'], 'India')
# (2) real India pairs
cat = pl.read_parquet(f'{O}/gate/india_real_cat.parquet')
out = {}
for tag in ('A', 'B'):
    s = pl.read_parquet(f'{D}/{tag}/train_pairs_India.parquet').rename({'ce_logit': f'z{tag}'})
    cat = cat.join(s, on=['s1_id', 'cand_id'], how='left')
    t = res[tag]['f05']['ce_logit']['t_from_train_country']
    cat = cat.with_columns(((pl.col(f'z{tag}') > t).cast(pl.Int8) == pl.col('label')).alias(f'ok{tag}'))
    y = cat['label'].to_numpy(); z = cat[f'z{tag}'].to_numpy(); p = 1 / (1 + np.exp(-z))
    out[tag] = dict(auc=round(roc_auc_score(y, z), 5), logloss=round(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)), 5), t=t,
                    acc=round(float(cat[f'ok{tag}'].mean()), 5))
print('\n== (2) REAL India pairs (1.01M, never trained on): AUC / logloss / accuracy at the US-tuned threshold')
for tag in ('A', 'B'):
    print(tag, out[tag])
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(34)
g = cat.group_by('arel', 'nrel_tt').agg(pl.len().alias('n'), pl.col('label').mean().round(3).alias('p_true'),
                                        pl.col('okA').mean().round(4).alias('acc_A'), pl.col('okB').mean().round(4).alias('acc_B')) \
       .with_columns((pl.col('acc_B') - pl.col('acc_A')).round(4).alias('dB_A')).sort('n', descending=True)
print(g.head(24))
sw = cat.filter('cat_swap')
print('\ncategory-swap sub-cell (A1 same street+number, one frequent category word -> another):', sw.height, 'pairs, P(true)', round(sw['label'].mean(), 4))
for tag in ('A', 'B'):
    fp = sw.filter(pl.col('label') == 0); tp = sw.filter(pl.col('label') == 1)
    print(f"  {tag}: accuracy {sw[f'ok{tag}'].mean():.4f}  false-accept rate on false swaps {1 - fp[f'ok{tag}'].mean():.4f}  recall on true swaps {tp[f'ok{tag}'].mean():.4f}")
sh = cat.filter(pl.col('arel') == 'A2 same street, other number')
print('\nA2 same street, other number (number-shift cell):', sh.height, 'P(true)', round(sh['label'].mean(), 4),
      {tag: round(float(sh[f'ok{tag}'].mean()), 4) for tag in ('A', 'B')})
json.dump({'universe': {k: v['f05']['ce_logit'] | {'auc': v['auc']} for k, v in res.items()}, 'india_pairs': out}, open(f'{O}/gate/gate_result.json', 'w'), indent=1)
g.write_csv(f'{O}/gate/gate_cells.csv')
