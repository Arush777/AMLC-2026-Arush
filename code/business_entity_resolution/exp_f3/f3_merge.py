"""exp26/f3 step 1 (box): add Qwen3-4B LoRA LLM cross-encoder scores to copies of the F2 CE-merged candidate tables.
mx_llm      = llm_logit of the pair (NaN when the pair was not scored)
mx_llm_rank = rank of mx_llm among the S1's scored rows of the table (1 = best, ordinal)
mx_llm_gap  = mx_llm minus the best OTHER scored row of the S1 (best row: minus the 2nd best; S1 with one scored row: NaN)
The mx_ prefix makes the patched src/features.py carry them as features (null -> NaN).
Usage: f3_merge.py CANDS SCORES OUT [OOF_FOR_COVERAGE]"""
import sys, polars as pl
cands, scores, out = sys.argv[1:4]; oof = sys.argv[4] if len(sys.argv) > 4 else None
sc = pl.read_parquet(scores, columns=['s1_id', 'cand_id', 'llm_logit']).unique(['s1_id', 'cand_id'])
n_nan = int(sc['llm_logit'].is_nan().sum() + sc['llm_logit'].is_null().sum())
sc = sc.filter(pl.col('llm_logit').is_not_nan() & pl.col('llm_logit').is_not_null()).with_columns(pl.col('llm_logit').cast(pl.Float32).alias('mx_llm')).drop('llm_logit')
n_in = len(sc)  # rank / gap only among scored pairs that are rows of this candidate table
sc = sc.join(pl.scan_parquet(cands).select('s1_id', 'cand_id').collect(), on=['s1_id', 'cand_id'], how='semi')
print(f'scores {n_in:,}; in candidate table {len(sc):,} (others dropped before rank / gap)', flush=True)
sc = sc.with_columns(pl.col('mx_llm').rank('ordinal', descending=True).over('s1_id').cast(pl.Float32).alias('mx_llm_rank'),
                     pl.col('mx_llm').max().over('s1_id').alias('_f'), pl.col('mx_llm').top_k(2).min().over('s1_id').alias('_s'),
                     pl.len().over('s1_id').alias('_n'))
sc = sc.with_columns(pl.when(pl.col('_n') < 2).then(None).when(pl.col('mx_llm_rank') == 1).then(pl.col('mx_llm') - pl.col('_s'))
                     .otherwise(pl.col('mx_llm') - pl.col('_f')).cast(pl.Float32).alias('mx_llm_gap')).drop('_f', '_s', '_n')
c = pl.scan_parquet(cands).join(sc.lazy(), on=['s1_id', 'cand_id'], how='left')
c.sink_parquet(out)
d = pl.scan_parquet(out).select(pl.len().alias('rows'), pl.col('mx_llm').is_not_null().sum().alias('scored'),
                                pl.col('s1_id').filter(pl.col('mx_llm').is_not_null()).n_unique().alias('s1_scored'),
                                pl.col('s1_id').n_unique().alias('s1_all')).collect().to_dicts()[0]
print(f'{out}: {d["rows"]:,} rows, {d["scored"]:,} with LLM score ({len(sc):,} scores in, {n_nan} NaN/null dropped); '
      f'S1 with >=1 scored row {d["s1_scored"]:,} of {d["s1_all"]:,}; scores not matching a cand row {len(sc) - d["scored"]:,}', flush=True)
if oof:
    o = pl.read_parquet(oof, columns=['s1_id', 'cand_id', 'label', 'cal']).join(sc.select('s1_id', 'cand_id', 'mx_llm'), on=['s1_id', 'cand_id'], how='left')
    pos = o.filter(pl.col('label') == 1)
    print(f'coverage: OOF rows {o.height:,}, scored {int(o["mx_llm"].is_not_null().sum()):,}; positives {pos.height:,}, scored '
          f'{int(pos["mx_llm"].is_not_null().sum()):,} ({pos["mx_llm"].is_not_null().mean():.5f}); '
          f'OOF rows cal>1e-3 {o.filter(pl.col("cal") > 1e-3).height:,}', flush=True)
x = pl.read_parquet(out, columns=['mx_llm', 'mx_llm_rank', 'mx_llm_gap']).filter(pl.col('mx_llm').is_not_null())
print(x.describe(), flush=True)
