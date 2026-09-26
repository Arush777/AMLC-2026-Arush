"""Build a full submission: US/IN rows from a base file (F6), France rows = a France selection +/- heuristic changes.
Usage: build_variant.py OUT.tsv BASE_FR_SEL.parquet CHANGES.parquet RULES(comma list, e.g. R1_decoyword_shift,R2_identical_shift,R4_unique_emptyaddr)"""
import sys, polars as pl
H = '/home/arush/amlc_ws'
out, sel_path, ch_path, rules = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(',')
base = pl.read_csv(f'{H}/amlc-scored/submissions/matching_results_0.98725.tsv', separator='\t', quote_char=None, infer_schema=False)
fr = set(pl.read_parquet(f'{H}/f2/data/t1_france.parquet').to_series(0).to_list())
sel = pl.read_parquet(sel_path).select('s1_id', 'cand_id').unique()
ch = pl.read_parquet(ch_path).filter(pl.col('rule').is_in(rules))
rm = ch.filter(pl.col('act') == 'remove').select('s1_id', 'cand_id'); ad = ch.filter(pl.col('act') == 'add').select('s1_id', 'cand_id')
new = pl.concat([sel.join(rm, on=['s1_id', 'cand_id'], how='anti').with_columns(pl.lit(0).alias('_pri')),
                 ad.join(sel, on=['s1_id', 'cand_id'], how='anti').with_columns(pl.lit(1).alias('_pri'))]).unique(['s1_id', 'cand_id'], keep='first', maintain_order=True)
# one parent per vendor (existing selections win over additions), then cap 11 per S1 (existing selections kept first)
new = new.sort('_pri', maintain_order=True).unique('cand_id', keep='first', maintain_order=True)
new = new.sort('_pri', maintain_order=True).with_columns(pl.int_range(pl.len()).over('s1_id').alias('_r')).filter(pl.col('_r') < 11).drop('_r', '_pri')
agg = new.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('m'))
b = base.with_columns(pl.col('source1_entity_id').is_in(list(fr)).alias('_fr'))
b = b.join(agg, left_on='source1_entity_id', right_on='s1_id', how='left').with_columns(
    pl.when(pl.col('_fr')).then(pl.col('m').fill_null('')).otherwise(pl.col('matched_entity_ids').fill_null('')).alias('matched_entity_ids')).select('source1_entity_id', 'matched_entity_ids')
assert b.height == 1_732_544 and b['source1_entity_id'].n_unique() == 1_732_544
b.write_csv(out, separator='\t', quote_style='never')
print(f'{out}: France pairs {sel.height:,} -> {new.height:,} (removed {rm.height:,}, added {ad.height:,}); France pairs/S1 {new.height / 259452:.3f}; '
      f'France empty S1 {(259452 - new["s1_id"].n_unique()) / 259452:.4f}')
