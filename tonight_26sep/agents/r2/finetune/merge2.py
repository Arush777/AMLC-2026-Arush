"""C3 merge: ce_merge.py twice — sim_ce* from SCORES_A (raw judge + noise strip), sim_ce2* from SCORES_B (canonical judge);
identical transform (sigmoid, rank within the S1's scored rows, gap to the S1's best). usage: merge2.py CANDS OUT A.parquet B.parquet"""
import sys, polars as pl
cands, out, sa, sb = sys.argv[1:5]
def feats(path, p):
    sc = pl.read_parquet(path).unique(['s1_id', 'cand_id'])
    sc = sc.with_columns((1 / (1 + (-pl.col('ce_logit')).exp())).cast(pl.Float32).alias(p)).drop('ce_logit')
    return sc.with_columns(pl.col(p).rank('ordinal', descending=True).over('s1_id').cast(pl.Float32).alias(f'{p}_rank'),
                           (pl.col(p).max().over('s1_id') - pl.col(p)).cast(pl.Float32).alias(f'{p}_gap'))
a, b = feats(sa, 'sim_ce'), feats(sb, 'sim_ce2')
pl.scan_parquet(cands).join(a.lazy(), on=['s1_id', 'cand_id'], how='left').join(b.lazy(), on=['s1_id', 'cand_id'], how='left').sink_parquet(out)
d = pl.scan_parquet(out).select(pl.len(), pl.col('sim_ce').is_not_null().sum().alias('a'), pl.col('sim_ce2').is_not_null().sum().alias('b')).collect()
print(out, d.to_dicts(), flush=True)
