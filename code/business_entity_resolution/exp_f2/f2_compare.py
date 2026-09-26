"""exp26/f2: France agreement of a matching TSV with reference TSVs (per France test S1, label-free).
Per reference: identical-set share (set(X) == set(R), empty == empty counts), both-empty / one-empty counts, and the
organiser per-S1 F0.5 of X scored with R as truth (empty/empty = 1, empty vs non-empty = 0, else 5tp/(4|X|+|R|)),
macro mean over France S1. Also X's own empty share and matches per S1.
Usage: f2_compare.py X.tsv NAME=REF.tsv [NAME=REF.tsv ...]"""
import sys, polars as pl
R = '/data/amlc'
fr = pl.read_parquet(f'{R}/parquet/t1.parquet', columns=['entity_id', 'country']).filter(pl.col('country').str.to_lowercase() == 'france')
fr = fr.select(pl.col('entity_id').alias('s1_id'))
def sets(path):
    d = pl.read_csv(path, separator='\t', quote_char=None, infer_schema_length=0, truncate_ragged_lines=True)
    d = d.rename({d.columns[0]: 's1_id', d.columns[1]: 'm'}).with_columns(pl.col('s1_id').str.strip_chars(), pl.col('m').fill_null('').str.strip_chars())
    d = fr.join(d, on='s1_id', how='left').with_columns(pl.col('m').fill_null(''))
    return d.with_columns(pl.col('m').str.split(',').list.eval(pl.element().str.strip_chars()).list.eval(pl.element().filter(pl.element() != ''))
                          .list.unique().list.sort().alias('m'))
x = sets(sys.argv[1]); n = x.height
nx = x['m'].list.len()
print(f'{sys.argv[1]}: France S1 {n:,}; empty share {(nx == 0).mean():.4f}; matches/S1 {nx.mean():.4f}; matches/non-empty {nx.filter(nx > 0).mean():.4f}')
for spec in sys.argv[2:]:
    name, path = spec.split('=', 1)
    r = sets(path).rename({'m': 'r'}); d = x.join(r, on='s1_id')
    d = d.with_columns(pl.col('m').list.len().alias('nx'), pl.col('r').list.len().alias('nr'),
                       pl.col('m').list.set_intersection(pl.col('r')).list.len().alias('tp'))
    f = pl.when((pl.col('nx') == 0) & (pl.col('nr') == 0)).then(1.0).when((pl.col('nx') == 0) | (pl.col('nr') == 0)).then(0.0) \
          .otherwise(5 * pl.col('tp') / (4 * pl.col('nx') + pl.col('nr')))
    d = d.with_columns(f.alias('f'), ((pl.col('nx') == pl.col('nr')) & (pl.col('tp') == pl.col('nx'))).alias('same'))
    print(f'  vs {name}: identical-set share {d["same"].mean():.4f} ({int(d["same"].sum()):,}/{n:,}); F0.5(X | {name} as truth) {d["f"].mean():.5f}; '
          f'ref empty {(d["nr"] == 0).mean():.4f}, ref matches/S1 {d["nr"].mean():.4f}; X-empty & ref-non-empty {int(((d["nx"] == 0) & (d["nr"] > 0)).sum()):,}; '
          f'X-non-empty & ref-empty {int(((d["nx"] > 0) & (d["nr"] == 0)).sum()):,}')
