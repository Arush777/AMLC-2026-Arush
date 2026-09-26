"""US/IN train analog: P(true) by the word a vendor adds relative to its S1 (same street+number vs other), labelled."""
import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(220); pl.Config.set_tbl_rows(70)
H = '/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'
o = pl.read_parquet(f'{H}/fv2/runs/v2/oof.parquet', columns=['s1_id', 'cand_id', 'label', 'cal']).filter(pl.col('cal') > 0.001)
print('pairs', o.height)
cols = ['entity_id', 'name_core', 'addr_street', 'addr_street_number', 'addr_city']
s1 = pl.read_parquet(f'{H}/blocks/norm/s1.parquet', columns=cols + ['country']).rename({c: c + '_1' for c in cols[1:]}).rename({'entity_id': 's1_id'})
ven = pl.concat([pl.read_parquet(f'{H}/blocks/norm/{t}.parquet', columns=cols + ['raw_address']) for t in ('s2', 's3')]).rename({c: c + '_2' for c in cols[1:]}).rename({'entity_id': 'cand_id'})
d = o.join(s1, on='s1_id', how='left').join(ven, on='cand_id', how='left')
tok = lambda c: pl.col(c).fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element() != ''))
d = d.with_columns(tok('name_core_1').alias('t1'), tok('name_core_2').alias('t2'))
d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'),
                   ((pl.col('addr_street_1') == pl.col('addr_street_2')) & (pl.col('addr_city_1') == pl.col('addr_city_2')) & (pl.col('addr_street_1') != '')).fill_null(False).alias('same_st'),
                   (pl.col('addr_street_number_1') == pl.col('addr_street_number_2')).fill_null(False).alias('same_num'),
                   (pl.col('raw_address').fill_null('').str.strip_chars() == '').alias('noaddr'))
d = d.with_columns(pl.when(pl.col('noaddr')).then(pl.lit('noaddr')).when(pl.col('same_st') & pl.col('same_num')).then(pl.lit('same_addr'))
                   .when(pl.col('same_st')).then(pl.lit('same_st_othernum')).otherwise(pl.lit('other')).alias('acell'))
# single added word, 0 or 1 dropped
x = d.filter((pl.col('add').list.len() == 1) & (pl.col('drop').list.len() <= 1)).with_columns(pl.col('add').list.first().alias('w'), (pl.col('drop').list.len() == 1).alias('with_drop'))
g = x.group_by('w', 'acell', 'with_drop').agg(pl.len().alias('n'), pl.col('label').mean().alias('p_true'), pl.col('cal').mean().alias('cal_mean')).filter(pl.col('n') >= 40)
top = x.group_by('w').len().sort('len', descending=True).head(40)['w'].to_list()
print(g.filter(pl.col('w').is_in(top) & (pl.col('acell') == 'same_addr')).pivot(on='with_drop', index='w', values=['n', 'p_true']).sort('n_false', descending=True, nulls_last=True))
print(g.filter(pl.col('w').is_in(top) & (pl.col('acell') == 'same_st_othernum')).pivot(on='with_drop', index='w', values=['n', 'p_true']).sort('n_false', descending=True, nulls_last=True))
d.select('s1_id', 'cand_id', 'label', 'cal', 'add', 'drop', 'acell', 'country').write_parquet(f'{W}/train_addword.parquet')
