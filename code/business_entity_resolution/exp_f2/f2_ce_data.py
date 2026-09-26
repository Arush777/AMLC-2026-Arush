"""exp26/f2 step B data (box): France transplant rows for the FR-CE fine-tune.
Transplant rows keep the (s1_id, cand_id, label, split) of their source pair in ce/train_pairs.parquet (real labels; S1
outside the 300k evaluated universe). Training rows: split == 'train', sampled by whole S1 group (seed 2026) so that the
transplant is at most CAP (default 0.30) of the combined training set (real train rows + transplant rows).
Held-out France slice: split == 'val' rows (transplants of the real validation S1, never trained on).
Usage: f2_ce_data.py TAG SRC.parquet [SRC2.parquet ...]  -> ce/extra_fr_TAG.parquet, ce/val_fr_TAG.parquet"""
import os, sys, polars as pl
R = '/data/amlc'; O = f'{R}/exp26/f2/ce'; tag, srcs = sys.argv[1], sys.argv[2:]
CAP = float(os.environ.get('CAP', 0.30)); SEED = 2026
real = pl.read_parquet(f'{R}/ce/train_pairs.parquet', columns=['s1_id', 'cand_id', 'split'])
n_real = real.filter(pl.col('split') == 'train').height
cap = int(CAP / (1 - CAP) * n_real)
cols = ['s1_id', 'cand_id', 'label', 'split', 'text_a', 'text_b']
parts = []
for f in srcs:
    d = pl.read_parquet(f)
    src = d['src'] if 'src' in d.columns else None
    d = d.select(cols).with_columns((src if src is not None else pl.lit(f'tp_{os.path.basename(f).split(".")[0]}')).alias('src'))
    d = d.filter(pl.col('text_a').is_not_null() & pl.col('text_b').is_not_null() & (pl.col('text_a') != '') & (pl.col('text_b') != ''))
    parts.append(d); print(f, d.height, d.group_by('split').agg(pl.len(), pl.col('label').mean().round(4)).sort('split').to_dicts(), flush=True)
d = pl.concat(parts).with_columns(pl.col('label').cast(pl.Float32))
# consistency with the real source pairs: same ids and split
chk = d.join(real, on=['s1_id', 'cand_id'], how='left', suffix='_real')
print('rows whose (s1_id, cand_id) is in ce/train_pairs', chk['split_real'].is_not_null().sum(), 'of', d.height,
      '| split mismatches', chk.filter(pl.col('split_real').is_not_null() & (pl.col('split') != pl.col('split_real'))).height, flush=True)
tr = d.filter(pl.col('split') == 'train'); va = d.filter(pl.col('split') == 'val')
g = tr.group_by('s1_id').len().sort('s1_id').sample(fraction=1.0, shuffle=True, seed=SEED).with_columns(pl.col('len').cum_sum().alias('cum'))
keep = g.filter(pl.col('cum') <= cap).select('s1_id')
trk = tr.join(keep, on='s1_id', how='semi').sample(fraction=1.0, shuffle=True, seed=SEED)
trk.write_parquet(f'{O}/extra_fr_{tag}.parquet'); va.write_parquet(f'{O}/val_fr_{tag}.parquet')
print(f'real train rows {n_real:,}; cap {CAP} -> max {cap:,} transplant rows; kept {trk.height:,} rows / {keep.height:,} S1 '
      f'of {tr.height:,} / {tr["s1_id"].n_unique():,}; share of combined train {trk.height / (trk.height + n_real):.4f}', flush=True)
print('extra', trk.group_by('src').agg(pl.len(), pl.col('label').mean().round(4)).sort('src').to_dicts(), flush=True)
print('val_fr', va.height, va.group_by('src').agg(pl.len(), pl.col('label').mean().round(4)).sort('src').to_dicts(), flush=True)
