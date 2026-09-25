"""Cap a prediction file at 11 matches per S1, keeping the highest calibrated probabilities (pair_probs from the same run)."""
import sys, polars as pl
tsv, probs, out = sys.argv[1:4]
d = pl.read_csv(tsv, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id': 's1_id'})
order = d.select('s1_id')
p = d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids': 'cand_id'}).filter(pl.col('cand_id') != '')
p = p.join(pl.read_parquet(probs, columns=['s1_id', 'cand_id', 'cal']), on=['s1_id', 'cand_id'], how='left')
n0 = p.height; over = p.group_by('s1_id').len().filter(pl.col('len') > 11).height
p = p.sort('cal', descending=True, nulls_last=True).with_columns(pl.int_range(pl.len()).over('s1_id').alias('r')).filter(pl.col('r') < 11)
g = p.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
order.join(g, on='s1_id', how='left', maintain_order='left').with_columns(pl.col('matched_entity_ids').fill_null('')).rename({'s1_id': 'source1_entity_id'}).write_csv(out, separator='\t', quote_style='never')
print(f'capped: {over} S1 over 11; pairs {n0:,} -> {p.height:,}')
