"""Assemble LOCO score files from scoring parts. usage: make_scores.py <parts_dir> <tag>
Writes loco/scores_<tag>1.parquet (new logit replaces the raw logit) and loco/scores_<tag>2.parquet (mean of the noise-strip A
logit and the new logit), both (s1_id, cand_id, ce_logit) over the 1,353,108 rehearsal pairs."""
import sys, glob, polars as pl, numpy as np
F = '/home/arush/amlc_ws/agents/r2/finetune'; parts, tag = sys.argv[1], sys.argv[2]
new = pl.concat([pl.read_parquet(p) for p in sorted(glob.glob(f'{parts}/*.parquet'))]).unique(['s1_id', 'cand_id'])
A = pl.read_parquet('/home/arush/amlc_ws/gates/noise/R/exp26/noise/scores_A.parquet')
assert new.height == A.height == 1353108, (new.height, A.height)
j = A.join(new, on=['s1_id', 'cand_id'], how='inner'); assert j.height == A.height
c = np.corrcoef(j['ce_logit'].to_numpy(), j['llm_logit'].to_numpy())[0, 1]
print(tag, 'rows', j.height, 'corr(A, new)', round(float(c), 4), 'A>0', round(float((j['ce_logit'] > 0).mean()), 4), 'new>0', round(float((j['llm_logit'] > 0).mean()), 4))
j.select('s1_id', 'cand_id', pl.col('llm_logit').alias('ce_logit')).write_parquet(f'{F}/loco/scores_{tag}1.parquet')
j.select('s1_id', 'cand_id', ((pl.col('ce_logit') + pl.col('llm_logit')) / 2).alias('ce_logit')).write_parquet(f'{F}/loco/scores_{tag}2.parquet')
print('wrote', f'{F}/loco/scores_{tag}1.parquet', f'{F}/loco/scores_{tag}2.parquet')
