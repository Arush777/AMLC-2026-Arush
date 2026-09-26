"""France union table: every pair selected by any system + votes + model scores + pattern flags."""
import os
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, numpy as np
H = '/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'
FR = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
sys_files = {'F6':'F6','F3':'F3','A1':'A1','A0':'A0','S0':'S0','C0':'C0','V0':'V0'}
P = {k: pl.read_parquet(f'{W}/fr/{v}.parquet').join(FR, on='s1_id') for k, v in sys_files.items()}
P['v2'] = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet').filter('selected').select('s1_id','cand_id')
P['nl'] = pl.read_parquet(f'{H}/fv2/runs/v2_nollm/fr_pred/pair_probs.parquet').filter('selected').select('s1_id','cand_id')
P['bl'] = pl.read_parquet(f'{H}/heur/sel_v3_blend.parquet').select('s1_id','cand_id')
P['op'] = pl.read_parquet(f'{H}/heur/sel_v3_blend_f6op.parquet').select('s1_id','cand_id')
U = pl.concat([d.select('s1_id','cand_id') for d in P.values()]).unique()
for k, d in P.items():
    U = U.join(d.with_columns(pl.lit(True).alias(k)), on=['s1_id','cand_id'], how='left').with_columns(pl.col(k).fill_null(False))
# model scores (v2 LLM fusion, no-LLM fusion) from the full candidate tables
pv = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id','cand_id','cal']).rename({'cal':'p_v2'})
pn = pl.read_parquet(f'{H}/fv2/runs/v2_nollm/fr_pred/pair_probs.parquet', columns=['s1_id','cand_id','cal']).rename({'cal':'p_nl'})
q35 = pl.read_parquet(f'{H}/fv2/tables/scores_q35_fr_test.parquet').rename({'llm_logit':'lg_q35'})
f3t = pl.scan_parquet(f'{H}/f2/f3/cands_fr_test_mx_ce_llm.parquet').select('s1_id','cand_id','sim_ce','mx_llm','rank_e5_full','rank_e5_name','sim_e5_full','sim_e5_name','mx_arel','mx_nrel','mx_n_add','mx_n_drop','mx_cat_swap','mx_num_shift_abs','mx_num_shift_small','mx_legal').collect()
U = U.join(pv, on=['s1_id','cand_id'], how='left').join(pn, on=['s1_id','cand_id'], how='left').join(q35, on=['s1_id','cand_id'], how='left').join(f3t, on=['s1_id','cand_id'], how='left')
U = U.with_columns(pl.col('p_v2').is_not_null().alias('in_w50'))
U.write_parquet(f'{W}/fr_union.parquet')
print(U.shape); print(U.null_count())
print(U.group_by('in_w50').len())
