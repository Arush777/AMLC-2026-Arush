"""Build the France evaluation universe: real test France S1 + real test France S2/S3 + Anupam's synthetic France
records (re-ID'd as S{source}-99NNNNNNNNN so the src prefix is S2/S3). Step 1: raw parquet for the synthetic tables."""
import polars as pl, os
R='/data/amlc'; F=f'{R}/frsyn'; os.makedirs(f'{F}/parquet', exist_ok=True); os.makedirs(f'{F}/norm', exist_ok=True)
s=pl.read_csv(f'{R}/cmp/synthetic_france.tsv', separator='\t', quote_char=None, infer_schema_length=0)
s=s.with_row_index('i').with_columns(pl.format('S{}-99{}', pl.col('source'), pl.col('i').cast(pl.Utf8).str.zfill(9)).alias('new_id'))
s.select('new_id','entity_id','source','true_source1_entity_id','decoy_type','lookalike_of_source1_entity_id').write_parquet(f'{F}/map.parquet')
for src in ('2','3'):
    t=s.filter(pl.col('source')==src).select(pl.col('new_id').alias('entity_id'),'business_name','business_address','country')
    t=t.with_row_index('rn').with_columns(pl.col('rn').cast(pl.Int64))
    t.write_parquet(f'{F}/parquet/sy{src}.parquet'); print('sy'+src, t.height, t.head(2).to_dicts())
