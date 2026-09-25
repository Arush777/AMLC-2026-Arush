"""Empirical P(true match | pattern) on labelled TRAIN candidate pairs (US/India, fine-tuned candidates):
same street & number with one name word swapped / added / identical name, etc."""
import polars as pl
R = '/data/amlc'
LEG = ['private', 'limited', 'pvt', 'ltd', 'llp', 'llc', 'inc', 'corp', 'co', 'company', 'corporation', 'lp', 'pc', 'pllc', 'the', 'of', 'and']
def load(t):
    d = pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'name_tokens', 'addr_street_number', 'addr_street'])
    return d.with_columns(pl.col('name_tokens').list.eval(pl.element().filter(~pl.element().is_in(LEG))).list.unique().alias('nt'), pl.col('addr_street_number').cast(pl.Utf8).fill_null(''), pl.col('addr_street').fill_null(''))
s1 = load('s1').rename({'entity_id': 's1_id', 'nt': 'n1', 'addr_street_number': 'no1', 'addr_street': 'st1'}).drop('name_tokens')
v = pl.concat([load('s2'), load('s3')]).rename({'entity_id': 'cand_id', 'nt': 'n2', 'addr_street_number': 'no2', 'addr_street': 'st2'}).drop('name_tokens')
gt = pl.read_parquet(f'{R}/parquet/pairs.parquet').rename({'a': 's1_id', 'b': 'cand_id'}).with_columns(pl.lit(1).alias('y'))
c = pl.scan_parquet(f'{R}/dense_ft/train_cands_scored.parquet').select('s1_id', 'cand_id').collect().sample(8_000_000, seed=1)
c = c.join(s1, on='s1_id').join(v, on='cand_id').join(gt, on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('y').fill_null(0))
c = c.with_columns(pl.col('n1').list.set_difference(pl.col('n2')).list.len().alias('only1'), pl.col('n2').list.set_difference(pl.col('n1')).list.len().alias('only2'),
                   pl.col('n1').list.set_intersection(pl.col('n2')).list.len().alias('common'),
                   ((pl.col('no1') != '') & (pl.col('no1') == pl.col('no2'))).alias('same_no'), ((pl.col('st1') != '') & (pl.col('st1') == pl.col('st2'))).alias('same_st'),
                   ((pl.col('no1') != '') & (pl.col('no2') != '') & (pl.col('no1') != pl.col('no2'))).alias('diff_no'), (pl.col('no2') == '').alias('no_no2'))
pat = (pl.when(pl.col('only1').eq(0) & pl.col('only2').eq(0)).then(pl.lit('identical name'))
       .when(pl.col('only1').eq(1) & pl.col('only2').eq(1) & pl.col('common').ge(1)).then(pl.lit('one word swapped'))
       .when(pl.col('only1').eq(0) & pl.col('only2').eq(1)).then(pl.lit('one word added'))
       .when(pl.col('only1').eq(1) & pl.col('only2').eq(0)).then(pl.lit('one word dropped'))
       .when(pl.col('common').eq(0)).then(pl.lit('no shared word (rename/other)')).otherwise(pl.lit('other name change')))
c = c.with_columns(pat.alias('name'), pl.when(pl.col('same_no') & pl.col('same_st')).then(pl.lit('same street+number')).when(pl.col('same_st') & pl.col('diff_no')).then(pl.lit('same street, other number'))
                   .when(pl.col('same_st') & pl.col('no_no2')).then(pl.lit('same street, record has no number')).otherwise(pl.lit('other/unknown address')).alias('addr'))
out = c.group_by('addr', 'name').agg(pl.len().alias('pairs'), pl.col('y').mean().round(3).alias('P_true')).filter(pl.col('pairs') >= 200).sort('addr', 'name')
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(140); print(out)
