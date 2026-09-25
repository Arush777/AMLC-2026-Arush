"""Expected precision of France pairs added / dropped by France v2 vs refined France, using P(true | pattern) measured on
labelled TRAIN pairs (US/India, same generator). Pattern = address relation x name relation."""
import polars as pl
R = '/data/amlc'
LEG_TR = ['private', 'limited', 'pvt', 'ltd', 'llp', 'llc', 'inc', 'corp', 'co', 'company', 'corporation', 'lp', 'pc', 'pllc', 'the', 'of', 'and']
LEG_FR = ['sarl', 'sas', 'eurl', 'sa', 'sasu', 'sci', 'ets', 'france', 'de', 'du', 'des', 'la', 'le', 'les', 'et', 'the', 'of', 'and']
def load(t, leg):
    d = pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'name_tokens', 'addr_street_number', 'addr_street'])
    return d.with_columns(pl.col('name_tokens').list.eval(pl.element().filter(~pl.element().is_in(leg))).list.unique().alias('nt'), pl.col('addr_street_number').cast(pl.Utf8).fill_null(''), pl.col('addr_street').fill_null(''))
def patterns(c):
    c = c.with_columns(pl.col('n1').list.set_difference(pl.col('n2')).list.len().alias('only1'), pl.col('n2').list.set_difference(pl.col('n1')).list.len().alias('only2'),
                       pl.col('n1').list.set_intersection(pl.col('n2')).list.len().alias('common'),
                       ((pl.col('no1') != '') & (pl.col('no1') == pl.col('no2'))).alias('same_no'), ((pl.col('st1') != '') & (pl.col('st1') == pl.col('st2'))).alias('same_st'),
                       ((pl.col('no1') != '') & (pl.col('no2') != '') & (pl.col('no1') != pl.col('no2'))).alias('diff_no'), (pl.col('no2') == '').alias('no_no2'))
    nm = (pl.when(pl.col('only1').eq(0) & pl.col('only2').eq(0)).then(pl.lit('identical')).when(pl.col('only1').eq(1) & pl.col('only2').eq(1) & pl.col('common').ge(1)).then(pl.lit('swap1'))
          .when(pl.col('only1').eq(0) & pl.col('only2').eq(1)).then(pl.lit('add1')).when(pl.col('only1').eq(1) & pl.col('only2').eq(0)).then(pl.lit('drop1'))
          .when(pl.col('common').eq(0)).then(pl.lit('noshared')).otherwise(pl.lit('otherchange')))
    ad = (pl.when(pl.col('same_no') & pl.col('same_st')).then(pl.lit('same st+no')).when(pl.col('same_st') & pl.col('diff_no')).then(pl.lit('same st, other no'))
          .when(pl.col('same_st') & pl.col('no_no2')).then(pl.lit('same st, rec no number')).otherwise(pl.lit('other/unknown addr')))
    return c.with_columns(nm.alias('name'), ad.alias('addr'))
# train rates
s1 = load('s1', LEG_TR).rename({'entity_id': 's1_id', 'nt': 'n1', 'addr_street_number': 'no1', 'addr_street': 'st1'}).drop('name_tokens')
v = pl.concat([load('s2', LEG_TR), load('s3', LEG_TR)]).rename({'entity_id': 'cand_id', 'nt': 'n2', 'addr_street_number': 'no2', 'addr_street': 'st2'}).drop('name_tokens')
gt = pl.read_parquet(f'{R}/parquet/pairs.parquet').rename({'a': 's1_id', 'b': 'cand_id'}).with_columns(pl.lit(1).alias('y'))
c = pl.scan_parquet(f'{R}/dense_ft/train_cands_scored.parquet').select('s1_id', 'cand_id').collect().sample(6_000_000, seed=1)
c = patterns(c.join(s1, on='s1_id').join(v, on='cand_id').join(gt, on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('y').fill_null(0)))
rates = c.group_by('addr', 'name').agg(pl.col('y').mean().alias('p_true'), pl.len().alias('n_train'))
# France pairs
f1 = load('t1', LEG_FR).rename({'entity_id': 's1_id', 'nt': 'n1', 'addr_street_number': 'no1', 'addr_street': 'st1'}).drop('name_tokens')
fv = pl.concat([load('t2', LEG_FR), load('t3', LEG_FR)]).rename({'entity_id': 'cand_id', 'nt': 'n2', 'addr_street_number': 'no2', 'addr_street': 'st2'}).drop('name_tokens')
fr_ids = pl.read_parquet(f'{R}/norm/t1.parquet', columns=['entity_id', 'country']).filter(pl.col('country') == 'france').select(pl.col('entity_id').alias('s1_id'))
def pairs(p):
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id': 's1_id'})
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids': 'cand_id'}).filter(pl.col('cand_id') != '').join(fr_ids, on='s1_id', how='semi')
ref = pairs(f'{R}/cmp/pf/matching_results_ce_USIN_refFR.tsv'); v2 = pairs(f'{R}/cmp/pf/matching_results_ce_USIN_ce2FR.tsv'); an = pairs(f'{R}/cmp/anupam_0982.tsv')
for nm, d in (('ADDED by France v2 (not in refined)', v2.join(ref, on=['s1_id', 'cand_id'], how='anti')), ('DROPPED by France v2 (in refined)', ref.join(v2, on=['s1_id', 'cand_id'], how='anti')),
              ('Anupam-only vs refined', an.join(ref, on=['s1_id', 'cand_id'], how='anti')), ('refined-only vs Anupam', ref.join(an, on=['s1_id', 'cand_id'], how='anti'))):
    x = patterns(d.join(f1, on='s1_id').join(fv, on='cand_id', how='left').with_columns(pl.col('n2').fill_null([]), pl.col('no2').fill_null(''), pl.col('st2').fill_null(''))).join(rates, on=['addr', 'name'], how='left')
    print(f'\n== {nm}: {x.height:,} pairs, expected true share (train rates) {x["p_true"].mean():.3f} -> ~{x["p_true"].sum():,.0f} true')
    print(x.group_by('addr', 'name').agg(pl.len().alias('pairs'), pl.col('p_true').first().round(3)).sort('pairs', descending=True).head(8))
