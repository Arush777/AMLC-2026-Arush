"""exp26/llm_ce LOCO: keep the LLM-CE scores (model trained on the SOURCE country) of the rows the source-only stock
LOCO model kept (models/loco_dense_<HOLDOUT>/oof.parquet cal > 1e-3, i.e. trained without any HOLDOUT label) and write them
as (s1_id, cand_id, ce_logit) = the input of scripts/ce_merge.py (sim_ce, sim_ce_rank, sim_ce_gap; rows outside stay null ->
-1 in features.py). The merge into the 79.6M-row stock candidates runs in the HF lane (box disk is full).
Usage: llm_loco_merge.py HOLDOUT SCORE_DIR OUT_SCORES"""
import sys, glob, polars as pl
R = '/data/amlc'; ho, sdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
keep = pl.scan_parquet(f'{R}/models/loco_dense_{ho}/oof.parquet').filter(pl.col('cal') > 1e-3).select('s1_id', 'cand_id').collect()
sc = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f'{sdir}/*.parquet'))]).unique(['s1_id', 'cand_id'])
m = keep.join(sc, on=['s1_id', 'cand_id'], how='left')
print(f'holdout {ho}: {keep.height:,} filter rows, {sc.height:,} scores in, {m["llm_logit"].null_count():,} filter rows without a score', flush=True)
assert m['llm_logit'].null_count() == 0
m.rename({'llm_logit': 'ce_logit'}).write_parquet(out); print('wrote', out, m.height, flush=True)
