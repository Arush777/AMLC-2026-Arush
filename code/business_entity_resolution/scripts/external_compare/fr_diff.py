"""What does a France prediction set add / drop relative to submission 1, and how much of it does Anupam's file share?"""
import sys, random, polars as pl
R='/data/amlc'; newp=sys.argv[1]
t1=pl.read_parquet(f'{R}/parquet/t1.parquet', columns=['entity_id','country','business_name','business_address']).rename({'entity_id':'s1_id'})
fr=t1.filter(pl.col('country')=='France')
tv=pl.concat([pl.read_parquet(f'{R}/parquet/{t}.parquet', columns=['entity_id','business_name','business_address']) for t in ('t2','t3')]).rename({'entity_id':'cand_id','business_name':'vn','business_address':'va'})
def pairs(p):
    d=pl.read_csv(p, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id':'s1_id'})
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids':'cand_id'}).filter(pl.col('cand_id')!='').join(fr.select('s1_id'), on='s1_id', how='semi')
new=pairs(newp); old=pairs(f'{R}/output_dense_1fold/matching_results.tsv'); an=pairs(f'{R}/cmp/anupam_0982.tsv')
add=new.join(old, on=['s1_id','cand_id'], how='anti'); drop=old.join(new, on=['s1_id','cand_id'], how='anti')
for nm,d in (('added vs sub1',add),('dropped vs sub1',drop),('kept (both)',new.join(old,on=['s1_id','cand_id']))):
    print(f"{nm:16s} {d.height:>8,} pairs | in Anupam's file {100*d.join(an,on=['s1_id','cand_id'],how='semi').height/max(d.height,1):5.1f}%")
s=add.join(an, on=['s1_id','cand_id'], how='anti').sample(12, seed=7).join(fr, on='s1_id').join(tv, on='cand_id')
print("\nsample of ADDED pairs that Anupam does NOT have:")
for r in s.iter_rows(named=True): print(f"  {r['business_name'][:34]:34s} | {str(r['business_address'])[:44]:44s} <-> {str(r['vn'])[:32]:32s} | {str(r['va'])[:44]}")
s=add.join(an, on=['s1_id','cand_id'], how='semi').sample(6, seed=7).join(fr, on='s1_id').join(tv, on='cand_id')
print("\nsample of ADDED pairs that Anupam ALSO has:")
for r in s.iter_rows(named=True): print(f"  {r['business_name'][:34]:34s} | {str(r['business_address'])[:44]:44s} <-> {str(r['vn'])[:32]:32s} | {str(r['va'])[:44]}")
