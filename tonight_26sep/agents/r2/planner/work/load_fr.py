"""Load the France rows of submission TSVs as (s1_id, cand_id) pair tables; cache to parquet (small)."""
import os, sys, polars as pl
H = '/home/arush/amlc_ws'; OUT = f'{H}/agents/r2/planner/work/fr'
os.makedirs(OUT, exist_ok=True)
FR = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
FILES = {
 'F6': f'{H}/amlc-scored/submissions/matching_results_0.98725.tsv',
 'F3': f'{H}/amlc-scored/submissions/matching_results_0.98683.tsv',
 'A1': f'{H}/amlc-scored/submissions/matching_results_0.98186.tsv',
 'A0': f'{H}/amlc-scored/submissions/matching_results_0.98120.tsv',
 'S0': f'{H}/amlc-scored/submissions/matching_results_0.96500.tsv',
 'C0': f'{H}/amlc-scored/submissions/matching_results_0.95500.tsv',
 'V0': f'{H}/amlc-scored/submissions/matching_results_0.92200.tsv',
}
for f in sorted(os.listdir(f'{H}/heur/subs')):
    FILES[f.replace('matching_results_', '').replace('.tsv', '')] = f'{H}/heur/subs/{f}'
def load(path):
    d = pl.read_csv(path, separator='\t', quote_char=None, infer_schema=False)
    d = d.rename({d.columns[0]: 's1_id', d.columns[1]: 'm'})
    return d
if __name__ == '__main__':
    for k, p in FILES.items():
        o = f'{OUT}/{k}.parquet'
        if os.path.exists(o): continue
        d = load(p)
        # all-country pairs (needed for US/IN comparisons too)
        pr = d.with_columns(pl.col('m').fill_null('').str.split(',')).explode('m').with_columns(pl.col('m').str.strip_chars()).filter(pl.col('m') != '').rename({'m': 'cand_id'})
        pr.write_parquet(o)
        print(k, d.height, pr.height, flush=True)
