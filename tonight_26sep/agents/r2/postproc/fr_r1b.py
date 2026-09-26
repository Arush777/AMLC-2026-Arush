"""R1b removal lists for France selections: vendor name core adds a decoy-only word {international, participations, holding,
distribution, snc} (any address). India analog (label-free decoy list): selected hits 0% true, removal +0.00017."""
import sys, polars as pl
W = '/home/arush/amlc_ws'; P = f'{W}/agents/r2/postproc'; k = ['s1_id', 'cand_id']
DEC = ['international', 'participations', 'holding', 'distribution', 'snc']
cols = ['entity_id', 'name_core']
S1T = pl.read_parquet(f'{W}/blocks/norm/t1.parquet', columns=cols + ['country']).filter(pl.col('country') == 'france').drop('country')
VT = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=cols + ['country']).filter(pl.col('country') == 'france').drop('country') for t in ('t2', 't3')])
tok = lambda c: pl.col(c).fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element() != ''))
a = S1T.select(pl.col('entity_id').alias('s1_id'), tok('name_core').alias('t1')); b = VT.select(pl.col('entity_id').alias('cand_id'), tok('name_core').alias('t2'))
fr = pl.read_parquet(f'{W}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
def from_tsv(p):
    x = pl.read_csv(p, separator='\t', quote_char=None, infer_schema=False).rename({'source1_entity_id': 's1_id'}).join(fr, on='s1_id')
    return x.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').filter(pl.col('matched_entity_ids') != '').select('s1_id', pl.col('matched_entity_ids').alias('cand_id'))
for nm, src in (('F6', f'{W}/heur/sel_F6.parquet'), ('v3u_R14', f'{P}/sel/fr_v3u_R14.parquet'), ('v3u_f6op_R14', f'{P}/sel/fr_v3u_f6op_R14.parquet'),
                ('F6R14_fill', f'{W}/agents/r2/planner/work/subs/matching_results_F6R14_fill.tsv')):
    s = from_tsv(src) if src.endswith('.tsv') else pl.read_parquet(src).select(k)
    d = s.join(a, on='s1_id', how='left').join(b, on='cand_id', how='left').with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'))
    r = d.filter(pl.col('add').list.eval(pl.element().is_in(DEC)).list.any().fill_null(False)).select(k)
    r.write_parquet(f'{P}/sel/fr_R1b_removes_{nm}.parquet'); print(f'{nm}: {s.height:,} France pairs; R1b removes {r.height:,} -> sel/fr_R1b_removes_{nm}.parquet')
