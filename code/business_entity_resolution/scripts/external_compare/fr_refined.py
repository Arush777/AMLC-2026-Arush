"""Refined France = submission-1 France pairs + blend-added France pairs whose record carries all of the S1's house
numbers or no number at all (blend additions with disagreeing numbers are number-shifted decoys: 5% shared with
Anupam's file vs 72-78% for the kept groups). One parent per record (submission 1 wins), <= 11 per S1.
Writes a France-only submission TSV (other countries empty) for combine_by_country.py."""
import polars as pl
R='/data/amlc'
t1o=pl.read_parquet(f'{R}/parquet/t1.parquet', columns=['entity_id']).rename({'entity_id':'s1_id'})
fr=pl.read_parquet(f'{R}/norm/t1.parquet', columns=['entity_id','country','addr_numbers']).filter(pl.col('country')=='france').rename({'entity_id':'s1_id','addr_numbers':'n1'})
tv=pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id','addr_numbers']) for t in ('t2','t3')]).rename({'entity_id':'cand_id','addr_numbers':'n2'})
def pairs(p):
    d=pl.read_csv(p, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id':'s1_id'})
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids':'cand_id'}).filter(pl.col('cand_id')!='').join(fr.select('s1_id'), on='s1_id', how='semi')
new=pairs(f'{R}/output_lgb_dense_w50/matching_results.tsv'); old=pairs(f'{R}/output_dense_1fold/matching_results.tsv')
add=new.join(old, on=['s1_id','cand_id'], how='anti').join(fr, on='s1_id').join(tv, on='cand_id', how='left')
add=add.with_columns(pl.col('n1').list.len().alias('k1'), pl.col('n2').fill_null([]).list.len().alias('k2'), pl.col('n1').list.set_intersection(pl.col('n2').fill_null([])).list.len().alias('ki'))
keep=add.filter((pl.col('k2')==0) | ((pl.col('k1')>0) & (pl.col('ki')==pl.col('k1')))).select('s1_id','cand_id')
keep=keep.join(old.select('cand_id'), on='cand_id', how='anti')            # record already has a parent in submission 1
keep=keep.unique('cand_id', keep='first')
res=pl.concat([old, keep])
res=res.with_columns(pl.int_range(pl.len()).over('s1_id').alias('r')).filter(pl.col('r')<11).select('s1_id','cand_id')
assert res.select('cand_id').is_duplicated().sum()==0
g=res.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
out=t1o.join(g, on='s1_id', how='left', maintain_order='left').with_columns(pl.col('matched_entity_ids').fill_null('')).rename({'s1_id':'source1_entity_id'})
out.write_csv(f'{R}/cmp/pf/france_refined_only.tsv', separator='\t', quote_style='never')
print(f'submission-1 France {old.height:,} + kept blend additions {keep.height:,} = {res.height:,} France pairs')
