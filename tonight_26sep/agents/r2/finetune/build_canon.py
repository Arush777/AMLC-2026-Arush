"""EXP-C data: canonical-view texts for the judge (train on normalised inputs, score on normalised inputs).
Canonical view of a record = name_translit (normaliser core name: legal form removed, honorifics/noise chars removed,
accents folded, Indic script transliterated, '&'->'and') + ' | ' + addr_tokens_translit joined (lower-case, street types
expanded, house-number prefixes H.no/Plot No/No. removed, zero padding removed, state canonical, Indic script
transliterated). Name only if the address is empty. Fallbacks: name_core, then lower(raw_name).
Writes (all local, nothing uploaded):
  data/canon_train_US.parquet   = loco_train_US split=train (200,000 rows, SAME ORDER as xw-q35-us's training file)
  data/canon_val.parquet        = vset real_us (first 20k of loco_train_US val, as t4_val) + in_h1_true (t4_val India H1
                                  pairs, ids recovered by exact raw-text join with the rehearsal pairs), split='val'
  data/canon_score.parquet      = the 1,353,108 India-rehearsal LLM pairs (788,392 US + 564,716 India), canonical texts
"""
import glob, time, polars as pl
T0 = time.time(); D = '/home/arush/amlc_ws/agents/r2/finetune/data'; N = '/home/arush/amlc_ws/blocks/norm'
H = '/home/arush/amlc_ws/hf/hub'
def log(*a): print(f'[+{time.time() - T0:5.0f}s]', *a, flush=True)
tr = pl.read_parquet(glob.glob(f'{H}/datasets--Arushhh--xw-q4d/snapshots/*/data/loco_train_US.parquet')[0])
sc = pl.read_parquet(glob.glob(f'{H}/datasets--Arushhh--xw-q35/snapshots/58c72b988d*/data/loco_score_IN.parquet')[0])
t4v = pl.read_parquet(glob.glob(f'{H}/datasets--Arushhh--xw-q35/snapshots/841dadf9de*/data/t4/t4_val.parquet')[0])
log('loaded', tr.height, sc.height, t4v.height)
# recover ids of t4_val rows (in_h1_true by raw text join with rehearsal pairs; real_us = first 20k of loco_train_US val)
vin = t4v.filter(pl.col('vset') == 'in_h1_true')
m = vin.join(sc.select('s1_id', 'cand_id', 'text_a', 'text_b'), on=['text_a', 'text_b'], how='left')
log('in_h1_true rows', vin.height, 'matched', m['s1_id'].is_not_null().sum(), 'dup-expanded rows', m.height)
m = m.filter(pl.col('s1_id').is_not_null()).unique(['text_a', 'text_b'], keep='first')
vus = tr.filter(pl.col('split') == 'val').head(20_000)
assert (vus.select('text_a', 'text_b').to_dicts()[:50] == t4v.filter(pl.col('vset') == 'real_us').select('text_a', 'text_b').to_dicts()[:50])
val_ids = pl.concat([vus.select('s1_id', 'cand_id', pl.col('label').cast(pl.Float32), pl.lit('real_us').alias('vset')),
                     m.select('s1_id', 'cand_id', pl.col('label').cast(pl.Float32), pl.lit('in_h1_true').alias('vset'))])
need = pl.concat([tr.select('s1_id', 'cand_id'), sc.select('s1_id', 'cand_id'), val_ids.select('s1_id', 'cand_id')]).unique()
s1_ids = need.select(pl.col('s1_id').alias('entity_id')).unique(); v_ids = need.select(pl.col('cand_id').alias('entity_id')).unique()
def canon(tables, ids):
    cols = ['entity_id', 'raw_name', 'name_core', 'name_translit', 'addr_tokens_translit']
    d = pl.concat([pl.scan_parquet(f'{N}/{t}.parquet').select(cols).join(ids.lazy(), on='entity_id', how='semi') for t in tables]).collect()
    d = d.unique('entity_id', keep='first')
    nt = pl.col('name_translit').fill_null('').str.strip_chars(); nc = pl.col('name_core').fill_null('').str.strip_chars()
    rn = pl.col('raw_name').fill_null('').str.to_lowercase().str.strip_chars()
    name = pl.when(nt != '').then(nt).when(nc != '').then(nc).otherwise(rn)
    addr = pl.col('addr_tokens_translit').list.join(' ').fill_null('').str.strip_chars()
    out = d.select('entity_id', pl.when(addr != '').then(name + pl.lit(' | ') + addr).otherwise(name).alias('text'))
    log('canon', tables, 'records', out.height, 'of', ids.height)
    return out
ca = canon(['s1'], s1_ids).rename({'entity_id': 's1_id', 'text': 'text_a'})
cb = canon(['s2', 's3'], v_ids).rename({'entity_id': 'cand_id', 'text': 'text_b'})
def attach(df):
    o = df.join(ca, on='s1_id', how='left').join(cb, on='cand_id', how='left')
    miss = o.select(pl.col('text_a').is_null().sum(), pl.col('text_b').is_null().sum()).row(0); assert miss == (0, 0), miss
    return o
t = attach(tr.filter(pl.col('split') == 'train').select('s1_id', 'cand_id', 'label', 'split'))
t.write_parquet(f'{D}/canon_train_US.parquet'); log('train', t.height, 'pos', round(t['label'].mean(), 5))
v = attach(val_ids).with_columns(pl.lit('val').alias('split'))
v.write_parquet(f'{D}/canon_val.parquet'); log('val', v.group_by('vset').agg(pl.len(), pl.col('label').mean()).to_dicts())
s = attach(sc.select('s1_id', 'cand_id'))
s.write_parquet(f'{D}/canon_score.parquet'); log('score', s.height)
# raw-view val (same pairs, raw texts) for a like-for-like before/after of the RAW judge if needed
rv = pl.concat([vus.select('s1_id', 'cand_id', 'text_a', 'text_b', pl.col('label').cast(pl.Float32), pl.lit('real_us').alias('vset')),
                m.select('s1_id', 'cand_id', 'text_a', 'text_b', pl.col('label').cast(pl.Float32), pl.lit('in_h1_true').alias('vset'))]).with_columns(pl.lit('val').alias('split'))
rv.write_parquet(f'{D}/raw_val.parquet')
for r in t.head(3).to_dicts() + s.tail(3).to_dicts(): log(r)
log('lengths chars mean', t.select((pl.col('text_a').str.len_chars() + pl.col('text_b').str.len_chars()).mean()).item(),
    'raw', tr.filter(pl.col('split') == 'train').select((pl.col('text_a').str.len_chars() + pl.col('text_b').str.len_chars()).mean()).item())
log('BUILD_DONE')
