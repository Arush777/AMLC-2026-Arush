"""Copy of ce_merge.py with the output column prefix as a parameter: adds <P>, <P>_rank, <P>_gap (P default sim_ce) where
<P> = sigmoid(ce_logit), <P>_rank = rank among the S1's scored candidates (1 = best), <P>_gap = best of the S1 minus this
one. Unscored rows stay null (features.py turns them into -1). Existing columns of CANDS are kept.
Usage: ce_merge_named.py PREFIX CANDS OUT SCORES.parquet [SCORES2 ...]"""
import sys, polars as pl
P, cands, out, scores = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sc = pl.concat([pl.read_parquet(p) for p in scores]).unique(['s1_id', 'cand_id'])
sc = sc.with_columns((1 / (1 + (-pl.col('ce_logit')).exp())).cast(pl.Float32).alias(P)).drop('ce_logit')
sc = sc.with_columns(pl.col(P).rank('ordinal', descending=True).over('s1_id').cast(pl.Float32).alias(f'{P}_rank'),
                     (pl.col(P).max().over('s1_id') - pl.col(P)).cast(pl.Float32).alias(f'{P}_gap'))
lc = pl.scan_parquet(cands)
assert P not in lc.collect_schema().names(), f'{P} already in {cands}'
lc.join(sc.lazy(), on=['s1_id', 'cand_id'], how='left').sink_parquet(out)
d = pl.scan_parquet(out).select(pl.len().alias('rows'), pl.col(P).is_not_null().sum().alias('scored')).collect()
print(f'{out}: {d["rows"][0]:,} rows, {d["scored"][0]:,} with {P} ({len(sc):,} scores in)', flush=True)
