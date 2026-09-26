"""Combine: US/IN rows from US_FILE + France rows from FR_FILE -> OUT (row order of FR_FILE's S1 list; header kept).
Checks: 1,732,544 unique S1; a vendor used by two S1 (cannot cross countries) reported; generator cap (5 S2 / 6 S3) reported.
Usage: combine.py US_FILE FR_FILE OUT"""
import os, sys
os.environ.setdefault('POLARS_MAX_THREADS', '8')
import polars as pl
H = '/home/arush/amlc_ws'
us_f, fr_f, out = sys.argv[1:4]
FR = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1'))
def read(p):
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema=False)
    return d.rename({d.columns[0]: 's1', d.columns[1]: 'm'}).with_columns(pl.col('m').fill_null(''))
U = read(us_f).join(FR, on='s1', how='anti'); F = read(fr_f).join(FR, on='s1')
o = read(us_f).select('s1').join(pl.concat([U, F]), on='s1', how='left', maintain_order='left')
assert o.height == 1_732_544 and o['s1'].n_unique() == 1_732_544, (o.height, o['s1'].n_unique())
pr = o.with_columns(pl.col('m').str.split(',')).explode('m').with_columns(pl.col('m').str.strip_chars()).filter(pl.col('m') != '')
dup = pr.group_by('m').len().filter(pl.col('len') > 1).height
cc = pr.with_columns(pl.col('m').str.slice(0, 2).alias('src')).group_by('s1', 'src').len()
viol = cc.filter(((pl.col('src') == 'S2') & (pl.col('len') > 5)) | ((pl.col('src') == 'S3') & (pl.col('len') > 6))).height
o.rename({'s1': 'source1_entity_id', 'm': 'matched_entity_ids'}).write_csv(out, separator='\t', quote_style='never')
print(f'wrote {out}: pairs {pr.height:,} (US/IN {pr.join(FR, left_on="s1", right_on="s1", how="anti").height:,}, France {pr.join(FR, on="s1").height:,}); vendors used twice: {dup}; cap violations: {viol}')
