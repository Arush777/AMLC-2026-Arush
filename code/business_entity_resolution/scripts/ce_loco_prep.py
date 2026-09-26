"""Cross-encoder leave-one-country-out data (box), all from the STOCK e5 candidates (dense/train_cands_scored.parquet,
clean for LOCO: the stock encoder never saw our labels).
Universe = the 300k S1 evaluated by train_matcher with --max-s1 300000 --seed 0 on these candidates (taken from the
oof.parquet of an existing LOCO run on the same candidates, argv[1]).
  train_pairs_{US,India}.parquet: per country, S1 OUTSIDE the universe (150k train + 5k val S1, seed 2026) ->
      positives among the stock candidates (<=3 per S1) + the 4 highest-sim_e5_full non-matching candidates.
      Columns as ce/train_pairs.parquet: s1_id, cand_id, label, split, text_a, text_b.
  score_part{k}.parquet (k < NSHARD): every stock-candidate row of the universe (s1_id, cand_id, text_a, text_b).
  universe_rows.parquet (box only): s1_id, cand_id, country, label, sim_e5_full of the scored rows (for CE-alone metrics).
Text = raw_name | raw_address (name only if no address), as scripts/ce_prep.py.
Usage: ce_loco_prep.py OOF_WITH_UNIVERSE OUT_DIR"""
import os, sys, time, polars as pl
R = '/data/amlc'; UNIV_OOF, O = sys.argv[1], sys.argv[2]; H = f'{O}/hub'; os.makedirs(H, exist_ok=True)
N_S1, N_VAL, SEED, NSHARD = 150_000, 5_000, 2026, 8
CANDS = f'{R}/dense/train_cands_scored.parquet'; T0 = time.time()
def log(*a): print(f'[+{time.time() - T0:5.0f}s]', *a, flush=True)
def texts(tables, ids):
    d = pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'raw_name', 'raw_address']) for t in tables])
    d = d.join(ids, on='entity_id', how='semi').unique('entity_id', keep='first')
    a = pl.col('raw_address').fill_null('').str.strip_chars(); n = pl.col('raw_name').fill_null('').str.strip_chars()
    return d.select('entity_id', pl.when(a != '').then(n + ' | ' + a).otherwise(n).alias('text'))
univ = pl.read_parquet(UNIV_OOF, columns=['s1_id']).unique().sort('s1_id'); log('universe S1', univ.height)
s1c = pl.read_parquet(f'{R}/norm/s1.parquet', columns=['entity_id', 'country']).rename({'entity_id': 's1_id'}).unique('s1_id', keep='first')
log('S1 countries', s1c.group_by('country').len().sort('country').to_dicts())
cmap = {'us': 'US', 'india': 'India'}
s1c = s1c.with_columns(pl.col('country').str.to_lowercase().replace_strict(cmap, default=None, return_dtype=pl.Utf8).alias('C')).drop('country')
univ.join(s1c, on='s1_id', how='left').write_parquet(f'{O}/universe_s1.parquet')
log('universe by country', univ.join(s1c, on='s1_id', how='left').group_by('C').len().sort('C').to_dicts())
cand_s1 = pl.scan_parquet(CANDS).select('s1_id').unique().collect()
outside = cand_s1.join(univ, on='s1_id', how='anti').join(s1c, on='s1_id', how='inner').sort('s1_id')
log('S1 with candidates', cand_s1.height, 'outside universe', outside.group_by('C').len().sort('C').to_dicts())
pools = []
for C in ('US', 'India'):
    p = outside.filter(pl.col('C') == C).sample(N_S1 + N_VAL, seed=SEED, shuffle=True).with_row_index('i')
    pools.append(p.with_columns(pl.when(pl.col('i') < N_VAL).then(pl.lit('val')).otherwise(pl.lit('train')).alias('split')).drop('i'))
pool = pl.concat(pools)
keep = pl.concat([pool.select('s1_id'), univ.select('s1_id')])
c = pl.scan_parquet(CANDS).select('s1_id', 'cand_id', 'sim_e5_full').join(keep.lazy(), on='s1_id', how='semi').collect()
log('candidate rows of sampled + universe S1', c.height)
gt = pl.read_parquet(f'{R}/parquet/pairs.parquet'); gt = gt.rename({gt.columns[0]: 's1_id', gt.columns[1]: 'cand_id'}).select('s1_id', 'cand_id').unique()
c = c.join(gt.with_columns(pl.lit(1, pl.Int8).alias('label')), on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('label').fill_null(0))
t1 = texts(['s1'], keep.rename({'s1_id': 'entity_id'})).rename({'entity_id': 's1_id', 'text': 'text_a'})
tv = texts(['s2', 's3'], c.select(pl.col('cand_id').alias('entity_id')).unique()).rename({'entity_id': 'cand_id', 'text': 'text_b'})
log('texts', t1.height, tv.height)
# ---- CE training pairs per country (S1 outside the universe)
ct = c.join(pool, on='s1_id', how='inner')
pos = ct.filter(pl.col('label') == 1).with_columns(pl.int_range(pl.len()).shuffle(seed=SEED).over('s1_id').alias('r')).filter(pl.col('r') < 3)
neg = ct.filter(pl.col('label') == 0).with_columns(pl.col('sim_e5_full').rank('ordinal', descending=True).over('s1_id').alias('r')).filter(pl.col('r') <= 4)
tr = pl.concat([pos.drop('r'), neg.drop('r')])
tr = tr.join(t1, on='s1_id', how='inner').join(tv, on='cand_id', how='inner')
for C in ('US', 'India'):
    x = tr.filter(pl.col('C') == C).select('s1_id', 'cand_id', 'label', 'split', 'text_a', 'text_b').sample(fraction=1.0, shuffle=True, seed=SEED)
    x.write_parquet(f'{H}/train_pairs_{C}.parquet')
    log(f'train pairs {C}', x.height, x.group_by('split', 'label').len().sort('split', 'label').to_dicts(),
        'S1', x.select('s1_id').n_unique(), 'pos S1 share', round(x.filter(pl.col('label') == 1).select('s1_id').n_unique() / x.select('s1_id').n_unique(), 4))
# ---- universe rows to score
u = c.join(univ, on='s1_id', how='semi').join(s1c, on='s1_id', how='left')
u.select('s1_id', 'cand_id', pl.col('C').alias('country'), 'label', 'sim_e5_full').write_parquet(f'{O}/universe_rows.parquet')
log('universe rows', u.height, u.group_by('C').agg(pl.len(), pl.col('label').sum()).sort('C').to_dicts())
us = u.select('s1_id', 'cand_id').join(t1, on='s1_id', how='left').join(tv, on='cand_id', how='left')
log('missing texts', us.select(pl.col('text_a').is_null().sum(), pl.col('text_b').is_null().sum()).to_dicts())
us = us.with_columns(pl.col('text_a').fill_null(''), pl.col('text_b').fill_null('')).with_row_index('i')
for k in range(NSHARD):
    us.filter(pl.col('i') % NSHARD == k).drop('i').write_parquet(f'{H}/score_part{k}.parquet')
log('wrote', NSHARD, 'shards; done')
