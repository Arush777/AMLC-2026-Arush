"""Blend-added France pairs split by house-number agreement with the S1 (from the normalised tables)."""
import polars as pl
R='/data/amlc'
fr=pl.read_parquet(f'{R}/norm/t1.parquet', columns=['entity_id','country','addr_numbers']).filter(pl.col('country')=='france').rename({'entity_id':'s1_id','addr_numbers':'n1'})
tv=pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id','addr_numbers']) for t in ('t2','t3')]).rename({'entity_id':'cand_id','addr_numbers':'n2'})
def pairs(p):
    d=pl.read_csv(p, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id':'s1_id'})
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids':'cand_id'}).filter(pl.col('cand_id')!='').join(fr.select('s1_id'), on='s1_id', how='semi')
new=pairs(f'{R}/output_lgb_dense_w50/matching_results.tsv'); old=pairs(f'{R}/output_dense_1fold/matching_results.tsv'); an=pairs(f'{R}/cmp/anupam_0982.tsv')
add=new.join(old, on=['s1_id','cand_id'], how='anti').join(fr, on='s1_id').join(tv, on='cand_id', how='left')
add=add.with_columns(pl.col('n1').list.len().alias('k1'), pl.col('n2').fill_null([]).list.len().alias('k2'),
                     pl.col('n1').list.set_intersection(pl.col('n2').fill_null([])).list.len().alias('ki'))
add=add.with_columns(pl.when(pl.col('k2')==0).then(pl.lit('record has no number')).when(pl.col('k1')==0).then(pl.lit('S1 has no number'))
                     .when(pl.col('ki')==pl.col('k1')).then(pl.lit('all S1 numbers present')).when(pl.col('ki')>0).then(pl.lit('some numbers shared'))
                     .otherwise(pl.lit('numbers disagree')).alias('num'))
add=add.with_columns(pl.struct(['s1_id','cand_id']).is_in(an.select(pl.struct(['s1_id','cand_id'])).to_series()).alias('in_an'))
print(add.group_by('num').agg(pl.len().alias('pairs'), (100*pl.col('in_an').mean()).round(1).alias('pct_in_Anupam')).sort('pairs', descending=True))
