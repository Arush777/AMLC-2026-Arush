"""Blind judge sample for France: pairs only in OUR file vs only in Anupam's (60 each, random), with file-agnostic
context (records both files link to the S1; other France S1 that also retrieved the record), plus 40 Frenchified
labelled validation pairs (train data, known answers) in the same format for judge calibration."""
import json, random, polars as pl
R = '/data/amlc'; OUR = f'{R}/cmp/pf/matching_results_ce_USIN_refFR.tsv'; HIS = f'{R}/cmp/anupam_0982.tsv'; random.seed(2026)
t1 = pl.read_parquet(f'{R}/parquet/t1.parquet', columns=['entity_id', 'country', 'business_name', 'business_address']).filter(pl.col('country') == 'France')
t1 = t1.select(pl.col('entity_id').alias('s1_id'), (pl.col('business_name') + ' | ' + pl.col('business_address').fill_null('')).alias('s1_text'))
tv = pl.concat([pl.read_parquet(f'{R}/parquet/{t}.parquet', columns=['entity_id', 'business_name', 'business_address']) for t in ('t2', 't3')])
tv = tv.select(pl.col('entity_id').alias('cand_id'), (pl.col('business_name') + ' | ' + pl.col('business_address').fill_null('(no address)')).alias('v_text'))
def pairs(p):
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id': 's1_id'})
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids': 'cand_id'}).filter(pl.col('cand_id') != '').join(t1.select('s1_id'), on='s1_id', how='semi')
o, h = pairs(OUR), pairs(HIS)
both = o.join(h, on=['s1_id', 'cand_id'])
oo = o.join(h, on=['s1_id', 'cand_id'], how='anti').sample(60, seed=11).with_columns(pl.lit('OURS_ONLY').alias('kind'))
ho = h.join(o, on=['s1_id', 'cand_id'], how='anti').sample(60, seed=12).with_columns(pl.lit('ANUPAM_ONLY').alias('kind'))
print('France pairs: ours', o.height, 'Anupam', h.height, 'both', both.height, 'ours-only', o.height - both.height, 'Anupam-only', h.height - both.height)
cz = pl.concat([pl.scan_parquet(f'{R}/dense/test_cands.parquet').select('s1_id', 'cand_id', 'sim_e5_full'), pl.scan_parquet(f'{R}/dense_w50/test_cands.parquet').select('s1_id', 'cand_id', 'sim_e5_full')])
smp = pl.concat([oo, ho])
comp = cz.join(smp.lazy().select('cand_id').unique(), on='cand_id').collect().join(t1, on='s1_id').sort('sim_e5_full', descending=True)
items = []
for r in smp.join(t1, on='s1_id').join(tv, on='cand_id').iter_rows(named=True):
    agreed = both.filter(pl.col('s1_id') == r['s1_id']).join(tv, on='cand_id')['v_text'].to_list()[:3]
    near = comp.filter((pl.col('cand_id') == r['cand_id']) & (pl.col('s1_id') != r['s1_id'])).unique('s1_id', keep='first', maintain_order=True)['s1_text'].to_list()[:2]
    items.append(dict(src='test', kind=r['kind'], s1_id=r['s1_id'], cand_id=r['cand_id'], A=r['s1_text'], B=r['v_text'], agreed=agreed, near=near))
fr = pl.read_parquet(f'{R}/ce/train_pairs_fr.parquet').filter(pl.col('split') == 'val')
cal = pl.concat([fr.filter(pl.col('label') == 1).sample(20, seed=3), fr.filter(pl.col('label') == 0).sample(20, seed=4)])
for r in cal.iter_rows(named=True):
    agreed = fr.filter((pl.col('s1_id') == r['s1_id']) & (pl.col('label') == 1) & (pl.col('cand_id') != r['cand_id']))['text_b'].to_list()[:3]
    items.append(dict(src='train_fr', kind='LABEL_' + str(r['label']), s1_id=r['s1_id'], cand_id=r['cand_id'], A=r['text_a'], B=r['text_b'], agreed=agreed, near=[]))
random.shuffle(items); ids = random.sample(range(1000, 9999), len(items))
for it, i in zip(items, ids): it['id'] = i
json.dump(items, open(f'{R}/cmp/judge_fr_key.json', 'w'))
def fmt(it):
    s = f"#{it['id']}\nENTITY: {it['A']}\nCANDIDATE RECORD: {it['B']}\n"
    s += 'Other records already linked to this entity: ' + (' ;; '.join(it['agreed']) if it['agreed'] else '(none listed)') + '\n'
    s += 'Other entities that also retrieved this record: ' + (' ;; '.join(it['near']) if it['near'] else '(none listed)') + '\n'
    return s
for b in range(0, len(items), 40):
    open(f'{R}/cmp/judge_fr_batch_{b // 40}.txt', 'w').write('\n'.join(fmt(it) for it in items[b:b + 40]))
print('items', len(items), 'batches', (len(items) + 39) // 40)
