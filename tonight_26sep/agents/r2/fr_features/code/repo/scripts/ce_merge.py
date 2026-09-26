"""Add cross-encoder features to a scored candidate file: sim_ce = sigmoid(ce_logit), sim_ce_rank = rank of sim_ce
among the S1's scored candidates (1 = best), sim_ce_gap = best sim_ce of the S1 minus this one. Unscored rows stay
null (features.py turns them into -1). Usage: ce_merge.py CANDS OUT SCORES.parquet [SCORES2 ...]"""
import sys, polars as pl
cands, out, scores = sys.argv[1], sys.argv[2], sys.argv[3:]
sc = pl.concat([pl.read_parquet(p) for p in scores]).unique(['s1_id', 'cand_id'])
sc = sc.with_columns((1 / (1 + (-pl.col('ce_logit')).exp())).cast(pl.Float32).alias('sim_ce')).drop('ce_logit')
sc = sc.with_columns(pl.col('sim_ce').rank('ordinal', descending=True).over('s1_id').cast(pl.Float32).alias('sim_ce_rank'),
                     (pl.col('sim_ce').max().over('s1_id') - pl.col('sim_ce')).cast(pl.Float32).alias('sim_ce_gap'))
c = pl.scan_parquet(cands).join(sc.lazy(), on=['s1_id', 'cand_id'], how='left')
c.sink_parquet(out)
d = pl.scan_parquet(out).select(pl.len().alias('rows'), pl.col('sim_ce').is_not_null().sum().alias('scored')).collect()
print(f'{out}: {d["rows"][0]:,} rows, {d["scored"][0]:,} with cross-encoder score ({len(sc):,} scores in)', flush=True)
