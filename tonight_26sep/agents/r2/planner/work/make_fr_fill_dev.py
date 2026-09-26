"""Reproducible France post-processing used in submission #1 (planner, 26 Sep 2026).
Input:  BASE.tsv = full submission whose France rows are F6 + R1 + R4 + KeyA + FILL (postproc heur/subs/F6_R14_KA_fill.tsv)
        our France-route v2 decisions (fv2/runs/v2/fr_pred/pair_probs.parquet, column `selected`)
        parsed France records (agents/ideas/france_route_scratch/fr_t{1,2,3}.parquet)
Rule DEV: add pairs that v2 selects, F6-based BASE does not, where the vendor is at the S1's exact address (same street,
        city and house number), shares >= 1 name-core token with the S1, drops <= 1 S1 token, and ALL added tokens are in
        {developpement} ∪ {et, fils, and, associes, cie, services}, at least one being 'developpement'; vendor not used in BASE.
Cap:    generator cap from train truth — at most 5 S2 and 6 S3 vendors per S1; over-cap groups drop non-F6 pairs first.
Output: OUT.tsv (US/IN rows untouched)."""
import os, sys
os.environ.setdefault('POLARS_MAX_THREADS', '8')
import polars as pl
H = '/home/arush/amlc_ws'; S = f'{H}/agents/ideas/france_route_scratch'
base_path, out_path = sys.argv[1], sys.argv[2]
F6_PATH = f'{H}/amlc-scored/submissions/matching_results_0.98725.tsv'
FILLW = ['et', 'fils', 'and', 'associes', 'cie', 'services']
def read(p):
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema=False)
    d = d.rename({d.columns[0]: 's1_id', d.columns[1]: 'm'})
    pr = d.with_columns(pl.col('m').fill_null('').str.split(',')).explode('m').with_columns(pl.col('m').str.strip_chars()).filter(pl.col('m') != '').rename({'m': 'cand_id'}).select('s1_id', 'cand_id')
    return d.select('s1_id'), pr
def rec(t):
    d = pl.read_parquet(f'{S}/fr_{t}.parquet', columns=['entity_id', 'name_core', 'addr_street_number', 'addr_street', 'addr_city'])
    return d.with_columns(pl.col('name_core').fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element() != '')).alias('tok'),
                          pl.col('addr_street_number').str.extract(r'^(\d+)').cast(pl.Int64, strict=False).alias('num'))
ids, base = read(base_path)
fr_ids = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
fr = base.join(fr_ids, on='s1_id'); usin = base.join(fr_ids, on='s1_id', how='anti')
v2 = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id', 'cand_id', 'selected']).filter('selected').select('s1_id', 'cand_id')
s1 = rec('t1').select(pl.col('entity_id').alias('s1_id'), pl.col('tok').alias('t1'), pl.col('num').alias('n1'), pl.col('addr_street').alias('st1'), pl.col('addr_city').alias('ci1'))
ven = pl.concat([rec('t2'), rec('t3')]).select(pl.col('entity_id').alias('cand_id'), pl.col('tok').alias('t2'), pl.col('num').alias('n2'), pl.col('addr_street').alias('st2'), pl.col('addr_city').alias('ci2'))
c = v2.join(fr, on=['s1_id', 'cand_id'], how='anti').join(s1, on='s1_id').join(ven, on='cand_id')
c = c.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).list.len().alias('n_drop'),
                   pl.col('t1').list.set_intersection(pl.col('t2')).list.len().alias('n_common'),
                   ((pl.col('st1') == pl.col('st2')) & (pl.col('ci1') == pl.col('ci2')) & (pl.col('st1') != '') & (pl.col('n1') == pl.col('n2'))).fill_null(False).alias('same_addr'))
dev = c.filter(pl.col('same_addr') & (pl.col('n_drop') <= 1) & (pl.col('n_common') >= 1) & (pl.col('add').list.len() >= 1)
               & pl.col('add').list.eval(pl.element().is_in(FILLW + ['developpement'])).list.all() & pl.col('add').list.contains('developpement'))
dev = dev.join(fr.select('cand_id'), on='cand_id', how='anti').unique('cand_id', keep='first', maintain_order=True).select('s1_id', 'cand_id')
new = pl.concat([fr, dev])
new = new.with_columns(pl.int_range(pl.len()).over('s1_id').alias('_r')).filter(pl.col('_r') < 11).drop('_r')
_, f6 = read(F6_PATH)
allp = pl.concat([usin, new]).join(f6.with_columns(pl.lit(True).alias('in_f6')), on=['s1_id', 'cand_id'], how='left').with_columns(pl.col('in_f6').fill_null(False), pl.col('cand_id').str.slice(0, 2).alias('src'))
allp = allp.sort(['s1_id', 'src', 'in_f6'], descending=[False, False, True]).with_columns(pl.int_range(pl.len()).over(['s1_id', 'src']).alias('r'))
cap = pl.when(pl.col('src') == 'S2').then(5).otherwise(6)
dropped = allp.filter(pl.col('r') >= cap); allp = allp.filter(pl.col('r') < cap)
agg = allp.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
out = ids.rename({'s1_id': 'source1_entity_id'}).join(agg, left_on='source1_entity_id', right_on='s1_id', how='left').with_columns(pl.col('matched_entity_ids').fill_null(''))
assert out.height == 1_732_544 and out['source1_entity_id'].n_unique() == 1_732_544
out.write_csv(out_path, separator='\t', quote_style='never')
print(f'DEV adds {dev.height:,}; over-cap drops {dropped.height}; France pairs {allp.join(fr_ids, on="s1_id").height:,}; wrote {out_path}')
