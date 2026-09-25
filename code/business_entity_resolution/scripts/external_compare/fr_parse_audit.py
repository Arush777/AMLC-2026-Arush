"""Parse audit: does the normaliser extract house numbers / city / state for France as well as for US/India?
Test tables (no labels); US and India shown for reference, S1 and vendor sides separately."""
import re, polars as pl
R = '/data/amlc'
def audit(tab, raw):
    n = pl.read_parquet(f'{R}/norm/{tab}.parquet', columns=['entity_id', 'country', 'addr_numbers', 'addr_street_number', 'addr_city', 'addr_state'])
    r = pl.read_parquet(f'{R}/parquet/{raw}.parquet', columns=['entity_id', 'business_address'])
    d = n.join(r, on='entity_id')
    d = d.with_columns(pl.col('business_address').fill_null('').str.contains(r'\d').alias('raw_has_digit'))
    out = d.group_by('country').agg(pl.len().alias('n'), pl.col('raw_has_digit').mean().alias('raw_has_digit'),
        (pl.col('addr_numbers').list.len() > 0).mean().alias('numbers_parsed'),
        (pl.col('addr_street_number').cast(pl.Utf8).fill_null('') != '').mean().alias('street_no_parsed'),
        (pl.col('addr_city').fill_null('') != '').mean().alias('city_parsed'), (pl.col('addr_state').fill_null('') != '').mean().alias('state_parsed')).sort('country')
    print(f'== {tab}'); print(out)
    fr = d.filter((pl.col('country') == 'france') & pl.col('raw_has_digit') & (pl.col('addr_numbers').list.len() == 0))
    print('   France rows with a digit but NO number parsed:', fr.height); [print('     ', x['business_address'], '->', x['addr_numbers']) for x in fr.head(10).iter_rows(named=True)]
audit('t1', 't1'); audit('t2', 't2')
