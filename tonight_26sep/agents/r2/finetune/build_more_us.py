"""EXP-M data (only used if chosen): 200k NEW US judge-training pairs, built exactly like exp26/ce_loco train_pairs_US
(positives + the 4 hardest stock-cosine negatives per S1, S1 outside the 300k LOCO universe) but from US S1 that are ALSO
outside xw-q35-us's own training S1 (loco_train_US), sampled 200k rows (seed 11). Texts = raw_name | raw_address
(name only if no address), as scripts/llm_ce_prep.py. Writes data/more_us_train.parquet (split='train')."""
import glob, time, polars as pl
T0 = time.time(); D = '/home/arush/amlc_ws/agents/r2/finetune/data'; N = '/home/arush/amlc_ws/blocks/norm'
C = '/home/arush/amlc_ws/blocks/exp26/ce_loco/data'; H = '/home/arush/amlc_ws/hf/hub'
def log(*a): print(f'[+{time.time() - T0:5.0f}s]', *a, flush=True)
uni = pl.read_parquet('/home/arush/amlc_ws/box/exp26/q35/Q_India/oof.parquet', columns=['s1_id']).unique()
old = pl.read_parquet(glob.glob(f'{H}/datasets--Arushhh--xw-q4d/snapshots/*/data/loco_train_US.parquet')[0], columns=['s1_id']).unique()
excl = pl.concat([uni, old]).unique(); log('excluded S1', excl.height)
c = (pl.scan_parquet(f'{C}/train_cands_scored.parquet').filter(pl.col('country') == 'us').select('s1_id', 'cand_id', 'sim_e5_full')
     .join(excl.lazy(), on='s1_id', how='anti'))
gt = pl.scan_parquet(f'{C}/pairs.parquet').select(pl.col('a').alias('s1_id'), pl.col('b').alias('cand_id'), pl.lit(1, dtype=pl.Int8).alias('label'))
c = c.join(gt, on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('label').fill_null(0)).collect()
log('US candidate rows outside universe+old', c.height, 'S1', c['s1_id'].n_unique(), 'pos', int(c['label'].sum()))
pos = c.filter(pl.col('label') == 1)
neg = (c.filter(pl.col('label') == 0).sort(['s1_id', 'sim_e5_full'], descending=[False, True])
       .group_by('s1_id', maintain_order=True).head(4))
pool = pl.concat([pos, neg]).select('s1_id', 'cand_id', 'label')
log('pool', pool.height, 'pos share', round(float(pool['label'].mean()), 4))
npos = round(0.38708 * 200_000)  # match xw-q35-us's training positive share (0.38708)
x = pl.concat([pool.filter(pl.col('label') == 1).sample(npos, seed=11), pool.filter(pl.col('label') == 0).sample(200_000 - npos, seed=12)]).sample(fraction=1.0, shuffle=True, seed=13)
def texts(tables, ids):
    d = pl.concat([pl.scan_parquet(f'{N}/{t}.parquet').select('entity_id', 'raw_name', 'raw_address').join(ids.lazy(), on='entity_id', how='semi') for t in tables]).collect()
    d = d.unique('entity_id', keep='first')
    a = pl.col('raw_address').fill_null('').str.strip_chars(); n = pl.col('raw_name').fill_null('').str.strip_chars()
    return d.select('entity_id', pl.when(a != '').then(n + ' | ' + a).otherwise(n).alias('text'))
ta = texts(['s1'], x.select(pl.col('s1_id').alias('entity_id')).unique()).rename({'entity_id': 's1_id', 'text': 'text_a'})
tb = texts(['s2', 's3'], x.select(pl.col('cand_id').alias('entity_id')).unique()).rename({'entity_id': 'cand_id', 'text': 'text_b'})
x = x.join(ta, on='s1_id', how='left').join(tb, on='cand_id', how='left')
assert x.select(pl.col('text_a').is_null().sum(), pl.col('text_b').is_null().sum()).row(0) == (0, 0)
x.with_columns(pl.lit('train').alias('split')).write_parquet(f'{D}/more_us_train.parquet')
log('more_us_train', x.height, 'pos share', round(float(x['label'].mean()), 4), 'S1', x['s1_id'].n_unique()); log(x.head(3).to_dicts())
