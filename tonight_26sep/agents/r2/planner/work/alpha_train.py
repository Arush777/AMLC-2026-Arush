import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
pl.Config.set_tbl_cols(14); pl.Config.set_tbl_width_chars(230); pl.Config.set_tbl_rows(60)
H='/home/arush/amlc_ws'
o = pl.read_parquet(f'{H}/fv2/runs/v2/oof.parquet', columns=['s1_id','cand_id','label','cal'])
cols = ['entity_id','name_core','addr_street','addr_street_number','addr_city']
s1 = pl.read_parquet(f'{H}/blocks/norm/s1.parquet', columns=cols+['country']).rename({c: c+'_1' for c in cols[1:]}).rename({'entity_id':'s1_id'})
ven = pl.concat([pl.read_parquet(f'{H}/blocks/norm/{t}.parquet', columns=cols+['raw_address']) for t in ('s2','s3')]).rename({c: c+'_2' for c in cols[1:]}).rename({'entity_id':'cand_id'})
d = o.join(s1, on='s1_id').join(ven, on='cand_id')
same_st = (pl.col('addr_street_1')==pl.col('addr_street_2')) & (pl.col('addr_city_1')==pl.col('addr_city_2')) & (pl.col('addr_street_1')!='')
d = d.filter(same_st).with_columns((pl.col('addr_street_number_1')==pl.col('addr_street_number_2')).alias('same_num'))
tok = lambda c: pl.col(c).fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element()!=''))
d = d.with_columns(tok('name_core_1').alias('t1'), tok('name_core_2').alias('t2'))
d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'), pl.col('t1').list.set_intersection(pl.col('t2')).list.len().alias('nc'))
x = d.filter((pl.col('add').list.len()>=1) & (pl.col('drop').list.len()<=1) & (pl.col('nc')>=1)).explode('add').rename({'add':'w'})
W = ['group','holdings','enterprises','industries','ventures','overseas','exports','india','solutions','technologies','trading','international','services','partners','co','company','center','service','associates']
g = x.filter(pl.col('w').is_in(W)).group_by('country','w').agg(pl.col('same_num').sum().alias('n_same'), (~pl.col('same_num')).sum().alias('n_shift'),
      pl.col('label').filter(pl.col('same_num')).mean().round(3).alias('P_true_same'), pl.col('label').filter(~pl.col('same_num')).mean().round(3).alias('P_true_shift'))
g = g.with_columns((pl.col('n_same')/pl.col('n_shift')).round(3).alias('alpha=same/shift')).sort('country','alpha=same/shift')
print(g)
