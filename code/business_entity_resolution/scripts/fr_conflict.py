"""France precision proxy without labels: share of France pairs whose record carries house numbers that all disagree
with the S1's (number-shifted decoy signature), and share also present in Anupam's file. Usage: fr_conflict.py name=tsv ..."""
import sys, polars as pl
R = '/data/amlc'
fr = pl.read_parquet(f'{R}/norm/t1.parquet', columns=['entity_id', 'country', 'addr_numbers']).filter(pl.col('country') == 'france').rename({'entity_id': 's1_id', 'addr_numbers': 'n1'})
tv = pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'addr_numbers']) for t in ('t2', 't3')]).rename({'entity_id': 'cand_id', 'addr_numbers': 'n2'})
def pairs(p):
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id': 's1_id'})
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids': 'cand_id'}).filter(pl.col('cand_id') != '').join(fr.select('s1_id'), on='s1_id', how='semi')
an = pairs(f'{R}/cmp/anupam_0982.tsv')
for arg in sys.argv[1:]:
    name, path = arg.split('=', 1); x = pairs(path).join(fr, on='s1_id').join(tv, on='cand_id', how='left')
    x = x.with_columns(pl.col('n1').list.len().alias('k1'), pl.col('n2').fill_null([]).list.len().alias('k2'), pl.col('n1').list.set_intersection(pl.col('n2').fill_null([])).list.len().alias('ki'))
    conf = x.filter((pl.col('k1') > 0) & (pl.col('k2') > 0) & (pl.col('ki') == 0)).height
    ina = x.join(an, on=['s1_id', 'cand_id'], how='semi').height
    print(f'{name:28s} France pairs {x.height:>8,} | numbers disagree {conf:>7,} ({100*conf/max(x.height,1):.2f}%) | also in Anupam {100*ina/max(x.height,1):.1f}%', flush=True)
