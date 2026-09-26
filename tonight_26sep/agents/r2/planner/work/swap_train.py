"""Train (labels, ALL w50 candidates of the 300k-S1 universe): same-address pairs where the vendor adds exactly one word
(and drops <= 1). Which added words are decoys? Focus: filler-like words (co, company, partners, associates, sons, enterprises,
traders, trading, group, holdings) vs category words."""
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
d = d.filter((pl.col('addr_street_1')==pl.col('addr_street_2')) & (pl.col('addr_city_1')==pl.col('addr_city_2')) & (pl.col('addr_street_number_1')==pl.col('addr_street_number_2')) & (pl.col('addr_street_1')!=''))
tok = lambda c: pl.col(c).fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element()!=''))
d = d.with_columns(tok('name_core_1').alias('t1'), tok('name_core_2').alias('t2'))
d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'), pl.col('t1').list.set_intersection(pl.col('t2')).list.len().alias('nc'))
x = d.filter((pl.col('add').list.len()==1) & (pl.col('drop').list.len()<=1) & (pl.col('nc')>=1)).with_columns(pl.col('add').list.first().alias('w'), (pl.col('drop').list.len()==1).alias('swap'))
print('same-address single-word additions (all candidates):', x.height, ' P(true)', round(x['label'].mean(),4))
g = x.group_by('country','swap').agg(pl.len(), pl.col('label').mean().round(4).alias('p_true'), (pl.col('cal')>0.5).mean().round(4).alias('sel_rate'))
print(g.sort('country','swap'))
W = ['co','company','partners','associates','associate','sons','and','enterprises','enterprise','traders','trading','group','holdings','services','industries','exports','international']
print(x.filter(pl.col('w').is_in(W)).group_by('country','w','swap').agg(pl.len().alias('n'), pl.col('label').mean().round(3).alias('p_true'), pl.col('label').filter(pl.col('cal')>0.5).mean().round(3).alias('p_true_sel')).sort('country','w','swap'))
lo = x.group_by('country','w').agg(pl.len().alias('n'), pl.col('label').mean().round(3).alias('p_true')).filter((pl.col('n')>=30) & (pl.col('p_true')<0.5)).sort('n', descending=True)
print('added words with P(true) < 0.5 at the same address (n>=30):'); print(lo.head(30))
