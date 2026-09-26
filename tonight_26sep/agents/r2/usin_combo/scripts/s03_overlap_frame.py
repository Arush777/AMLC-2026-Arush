"""Build the labelled overlap O = F6 HOLD S1 ∩ our 300k OOF S1 and a union pair frame on O:
F6's decisions (t 0.5, margin 0.3, caps 5 S2 / 6 S3; from v_scores), F6's p, our CE/LLM OOF p and decoded selections,
truth and FP visibility class. Output work/O_pairs.parquet, work/O_s1.parquet, work/f6_dec_hold.parquet"""
import sys, time
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
t0 = time.time()
s1m = pl.read_parquet(f'{W}/f6_map_s1.parquet')            # di, entity_id, country, split, half
pm = pl.read_parquet(f'{W}/f6_map_pool.parquet')            # qi, entity_id, src, country, s1, s1_split, grp
V = pl.read_parquet('/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet', columns=['qi', 'di', 'src', 'label', 'p'])
V = V.join(pm.select('qi', pl.col('entity_id').alias('cand_id')), on='qi').join(s1m.select('di', pl.col('entity_id').alias('s1_id')), on='di')
# ---- F6 rule
srt = V.sort(['qi', 'p'], descending=[False, True]).with_columns(pl.col('p').cum_count().over('qi').alias('_k'))
best = srt.filter(pl.col('_k') == 1).join(srt.filter(pl.col('_k') == 2).select('qi', pl.col('p').alias('p2')), on='qi', how='left').with_columns(
    pl.col('p2').fill_null(0.0))
dec = best.filter((pl.col('p') >= 0.5) & (pl.col('p') - pl.col('p2') >= 0.3))
dec = dec.with_columns(pl.col('p').rank('ordinal', descending=True).over(['di', 'src']).alias('_r'))
dec = dec.filter(((pl.col('src') == 2) & (pl.col('_r') <= 5)) | ((pl.col('src') == 3) & (pl.col('_r') <= 6)))
dec.select('s1_id', 'cand_id', 'qi', 'di', 'src', 'p', 'p2', 'label').write_parquet(f'{W}/f6_dec_hold.parquet')
print('F6 decisions on V', dec.height, f'{time.time()-t0:.0f}s')
# vendor -> F6-assigned S1 (anywhere)
f6_owner = dec.select('cand_id', pl.col('s1_id').alias('f6_owner'))
# F6 best S1 per vendor and its p (for vendor-level logic)
f6_best = best.select('cand_id', pl.col('s1_id').alias('f6_top'), pl.col('p').alias('f6_top_p'), 'p2')
# ---- our OOFs
ce = pl.read_parquet(f'{W}/oof_lgb_dense_ft_ce.parquet', columns=['s1_id', 'cand_id', 'label', 'cal', 'sel', 'fold']).rename(
    {'cal': 'p_ce', 'sel': 'sel_ce', 'label': 'lab_oof'})
llm = pl.read_parquet(f'{W}/oof_usin_llm.parquet', columns=['s1_id', 'cand_id', 'cal', 'sel']).rename({'cal': 'p_llm', 'sel': 'sel_llm'})
ours = ce.join(llm, on=['s1_id', 'cand_id'], how='full', coalesce=True)
print('our rows', ours.height, 'ce', ce.height, 'llm', llm.height)
hold = s1m.filter(pl.col('split') == 'HOLD').select(pl.col('entity_id').alias('s1_id'), 'country', 'half')
O = hold.join(ours.select('s1_id').unique(), on='s1_id')
print('O size', O.height, dict(O.group_by('country').len().iter_rows()))
# ---- truth
pairs = pl.read_parquet('/home/arush/amlc_ws/f2/data/pairs.parquet').rename({'a': 'true_s1', 'b': 'cand_id'})
nt = pairs.join(O.select(pl.col('s1_id').alias('true_s1')), on='true_s1').group_by('true_s1').agg(n=pl.len()).rename({'true_s1': 's1_id'})
O = O.join(nt, on='s1_id', how='left').with_columns(pl.col('n').fill_null(0))
# ---- union pair frame on O
Vo = V.join(O.select('s1_id'), on='s1_id').select('s1_id', 'cand_id', pl.col('p').alias('p_f6'))
Do = dec.join(O.select('s1_id'), on='s1_id').select('s1_id', 'cand_id', pl.lit(True).alias('sel_f6'))
Uo = ours.join(O.select('s1_id'), on='s1_id')
T = pl.concat([Vo.select('s1_id', 'cand_id'), Do.select('s1_id', 'cand_id'), Uo.select('s1_id', 'cand_id'),
               pairs.join(O.select(pl.col('s1_id').alias('true_s1')), on='true_s1').select(pl.col('true_s1').alias('s1_id'), 'cand_id')]).unique()
T = T.join(Vo, on=['s1_id', 'cand_id'], how='left').join(Do, on=['s1_id', 'cand_id'], how='left').join(Uo, on=['s1_id', 'cand_id'], how='left')
T = T.with_columns(pl.col('sel_f6').fill_null(False), pl.col('sel_ce').fill_null(False), pl.col('sel_llm').fill_null(False))
T = T.join(pairs.select('cand_id', 'true_s1'), on='cand_id', how='left')
T = T.join(pm.select(pl.col('entity_id').alias('cand_id'), 'grp'), on='cand_id', how='left').with_columns(
    pl.col('grp').fill_null('ENC'))
T = T.with_columns(pl.when(pl.col('true_s1') == pl.col('s1_id')).then(pl.lit('tp'))
                   .when(pl.col('grp') == 'D_v').then(pl.lit('xd'))
                   .when(pl.col('grp') == 'HOLD').then(pl.lit('xo')).otherwise(pl.lit('unobs')).alias('kind'))
T = T.join(f6_owner, on='cand_id', how='left').join(f6_best, on='cand_id', how='left')
T = T.join(O.select('s1_id', 'country'), on='s1_id')
T = T.with_columns(pl.col('cand_id').str.slice(0, 2).alias('src'))
T.write_parquet(f'{W}/O_pairs.parquet'); O.write_parquet(f'{W}/O_s1.parquet')
print('union pairs', T.height, f'{time.time()-t0:.0f}s')
print(T.group_by('kind').agg(pl.len(), pl.col('sel_f6').sum().alias('f6'), pl.col('sel_ce').sum().alias('ce'), pl.col('sel_llm').sum().alias('llm')))
# sanity: labels agree
chk = T.filter(pl.col('lab_oof').is_not_null())
print('oof label vs truth agree', ((chk['lab_oof'] == 1) == (chk['kind'] == 'tp')).mean())
