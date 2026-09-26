"""Assemble a full submission: US/IN rows from a US/IN decision set, France rows from an existing France-bearing TSV.
Usage: build_full.py OUT.tsv USIN_DECISIONS.(parquet|tsv) FRANCE_SOURCE.tsv
- USIN_DECISIONS: pairs (s1_id, cand_id) covering the US/IN S1 (S1 absent from it are written empty); a .tsv is read in the
  submission format and only its US/IN rows are used.
- FRANCE_SOURCE: a full submission TSV; only its France rows are used.
Checks: 1,732,544 unique S1; every vendor at most once in the whole file; <= 11 matches per S1; US/IN-only ids in US/IN rows."""
import sys, polars as pl
H = '/home/arush/amlc_ws'
out, usin_path, fr_path = sys.argv[1:4]
t1 = pl.read_csv(f'{H}/raw/dataset/test/test_source1.tsv', separator='\t', quote_char=None, infer_schema=False).select(
    pl.col('entity_id').alias('s1_id'), pl.col('country').str.to_lowercase().alias('country'))
def pairs_from_tsv(p):
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema=False).rename({'source1_entity_id': 's1_id'})
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids') \
            .filter(pl.col('matched_entity_ids').str.strip_chars() != '').select('s1_id', pl.col('matched_entity_ids').str.strip_chars().alias('cand_id'))
usin = (pl.read_parquet(usin_path) if usin_path.endswith('.parquet') else pairs_from_tsv(usin_path)).select('s1_id', 'cand_id').unique()
usin = usin.join(t1.filter(pl.col('country') != 'france'), on='s1_id', how='semi')
fr = pairs_from_tsv(fr_path).join(t1.filter(pl.col('country') == 'france'), on='s1_id', how='semi')
allp = pl.concat([usin, fr])
dup_v = allp.group_by('cand_id').len().filter(pl.col('len') > 1).height
cap = allp.group_by('s1_id').len()['len'].max()
assert dup_v == 0, f'{dup_v} vendors assigned twice'
srcap = allp.with_columns(pl.col('cand_id').str.slice(0, 2).alias('src')).group_by('s1_id', 'src').len()
over = srcap.filter(((pl.col('src') == 'S2') & (pl.col('len') > 5)) | ((pl.col('src') == 'S3') & (pl.col('len') > 6))).height
assert over == 0, f'{over} S1 exceed the 5 S2 / 6 S3 per-source cap'
assert cap <= 11, f'max matches per S1 {cap} > 11'
agg = allp.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
b = t1.select('s1_id').join(agg, on='s1_id', how='left').with_columns(pl.col('matched_entity_ids').fill_null('')).rename({'s1_id': 'source1_entity_id'})
assert b.height == 1_732_544 and b['source1_entity_id'].n_unique() == 1_732_544
b.write_csv(out, separator='\t', quote_style='never')
st = allp.join(t1, on='s1_id').group_by('country').agg(pl.len().alias('pairs'), pl.col('s1_id').n_unique().alias('s1_nonempty'))
print(out, st.sort('country').to_dicts(), f'max/S1 {cap}, duplicate vendors {dup_v}')
