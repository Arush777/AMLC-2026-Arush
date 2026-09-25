"""Per-country submission: US/India rows from USIN_TSV, France rows from FR_TSV (both full submission files).
Checks: no vendor record with two parents, <= 11 matches per S1 (keeps the file's order otherwise), row order of test S1.
Usage: combine_by_country.py USIN_TSV FR_TSV OUT_TSV"""
import sys, polars as pl
usin, frt, out = sys.argv[1:4]
t1 = pl.read_parquet('/data/amlc/parquet/t1.parquet', columns=['entity_id', 'country']).rename({'entity_id': 's1_id'})
def pairs(p):
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id': 's1_id'})
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids': 'cand_id'}).filter(pl.col('cand_id') != '')
a = pairs(usin).join(t1.filter(pl.col('country') != 'France'), on='s1_id', how='semi')
b = pairs(frt).join(t1.filter(pl.col('country') == 'France'), on='s1_id', how='semi')
allp = pl.concat([a, b])
assert allp.select('cand_id').is_duplicated().sum() == 0, 'vendor with two parents'
mx = allp.group_by('s1_id').len()['len'].max(); assert mx <= 11, f'row with {mx} matches'
g = allp.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
res = t1.select(pl.col('s1_id').alias('source1_entity_id')).join(g.rename({'s1_id': 'source1_entity_id'}), on='source1_entity_id', how='left', maintain_order='left').with_columns(pl.col('matched_entity_ids').fill_null(''))
res.write_csv(out, separator='\t', quote_style='never')
print(f'US/India pairs {a.height:,} | France pairs {b.height:,} | rows {res.height:,} | empty {(res["matched_entity_ids"] == "").sum():,} | max/row {mx}')
