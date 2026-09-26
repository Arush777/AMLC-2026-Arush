"""Box: France test pairs for cross-encoder scoring (exp26/ce_m3). For each route, rows of that route's test pair_probs
whose S1 is French with cal > 1e-3, with text like ce_prep.py (raw_name | raw_address, name only if no address) from
norm/t1 (S1) and norm/t2,t3 (records). Writes OUT_DIR/score_test_fr_w50.parquet and OUT_DIR/score_test_fr_stock.parquet
(s1_id, cand_id, text_a, text_b), plus how many pairs are already covered by the CE v1 test shards."""
import os, sys, polars as pl
R = '/data/amlc'; O = sys.argv[1] if len(sys.argv) > 1 else f'{R}/exp26/ce_m3/fr_pairs'; os.makedirs(O, exist_ok=True)
ROUTES = {'w50': f'{R}/output_lgb_dense_w50/pair_probs.parquet', 'stock': f'{R}/output_dense_1fold_probs/pair_probs.parquet'}
def texts(tables):
    d = pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'raw_name', 'raw_address']) for t in tables])
    a = pl.col('raw_address').fill_null('').str.strip_chars(); n = pl.col('raw_name').fill_null('').str.strip_chars()
    return d.select('entity_id', pl.when(a != '').then(n + ' | ' + a).otherwise(n).alias('text'))
fr = pl.read_parquet(f'{R}/norm/t1.parquet', columns=['entity_id', 'country']).filter(pl.col('country') == 'france').select(pl.col('entity_id').alias('s1_id'))
t1 = texts(['t1']).rename({'entity_id': 's1_id', 'text': 'text_a'}); tv = texts(['t2', 't3']).rename({'entity_id': 'cand_id', 'text': 'text_b'})
v1 = pl.concat([pl.read_parquet(f'{R}/ce/score_test_part{k}.parquet', columns=['s1_id', 'cand_id']) for k in range(4)])
for name, path in ROUTES.items():
    p = pl.scan_parquet(path).filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id').join(fr.lazy(), on='s1_id', how='semi').collect()
    n0 = p.height; p = p.join(t1, on='s1_id').join(tv, on='cand_id')
    assert p.height == n0, (name, n0, p.height)
    p.write_parquet(f'{O}/score_test_fr_{name}.parquet')
    ov = p.join(v1, on=['s1_id', 'cand_id'], how='semi').height
    print(f'{name}: {p.height:,} France pairs (cal > 1e-3), {p["s1_id"].n_unique():,} S1; {ov:,} also in the CE v1 test shards', flush=True)
