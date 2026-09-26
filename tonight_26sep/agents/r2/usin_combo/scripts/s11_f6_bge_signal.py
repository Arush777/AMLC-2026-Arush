"""Attach F6's listwise bge-reranker-v2-m3 score (ce2) and its softmax-with-null (pnull) to O pairs (HOLD: pool_ce) and to the
test union (test_ce): a deployable proxy of F6's confidence (93% of F6's LightGBM gain is ce2_pnull)."""
import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from common import *
R = '/home/arush/amlc_ws/f6/models/reranker_bgerr_full'


def pnull(df):
    return df.with_columns((pl.col('ce').exp() / (pl.col('ce').exp().sum().over('qi') + 1.0)).alias('pnull'),
                           pl.col('ce').rank('ordinal', descending=True).over('qi').alias('ce_rank'))


# ---- HOLD / O
pc = pnull(pl.read_parquet(f'{R}/pool_ce.parquet'))
pm = pl.read_parquet(f'{W}/f6_map_pool.parquet', columns=['qi', 'entity_id']).rename({'entity_id': 'cand_id'})
s1m = pl.read_parquet(f'{W}/f6_map_s1.parquet', columns=['di', 'entity_id']).rename({'entity_id': 's1_id'})
pc = pc.join(pm, on='qi').join(s1m, on='di').select('s1_id', 'cand_id', pl.col('ce').alias('ce2'), 'pnull', 'ce_rank')
T = pl.read_parquet(f'{W}/O_pairs.parquet')
T = T.join(pc, on=['s1_id', 'cand_id'], how='left')
print('O pairs with ce2:', T['ce2'].is_not_null().sum(), 'of', T.height, '| among p_f6 not null:', T.filter(pl.col('p_f6').is_not_null())['ce2'].is_not_null().mean())
print('corr(p_f6, pnull) on O (spearman):', T.filter(pl.col('p_f6').is_not_null() & pl.col('pnull').is_not_null()).select(
    pl.corr('p_f6', 'pnull', method='spearman')).item())
T.write_parquet(f'{W}/O_pairs.parquet')
# ---- test
t1 = pl.read_csv('/home/arush/amlc_ws/raw/dataset/test/test_source1.tsv', separator='\t', quote_char=None, infer_schema=False,
                 columns=['entity_id']).with_row_index('di').rename({'entity_id': 's1_id'})
t23 = pl.concat([pl.read_csv(f'/home/arush/amlc_ws/raw/dataset/test/test_source{i}.tsv', separator='\t', quote_char=None, infer_schema=False,
                             columns=['entity_id']) for i in (2, 3)]).with_row_index('qi').rename({'entity_id': 'cand_id'})
print('test S1', t1.height, 'test vendors', t23.height)
tc = pnull(pl.read_parquet(f'{R}/test_ce.parquet')).join(t23, on='qi').join(t1, on='di').select('s1_id', 'cand_id', pl.col('ce').alias('ce2'), 'pnull', 'ce_rank')
X = pl.read_parquet(f'{W}/test_usin_union.parquet').join(tc, on=['s1_id', 'cand_id'], how='left')
# verify mapping: F6-selected test pairs should almost always be F6's bge top-1 with high pnull
chk = X.filter(pl.col('sel_f6'))
print('test F6-selected pairs with ce2:', chk['ce2'].is_not_null().mean(), '| ce_rank==1:', (chk['ce_rank'] == 1).mean(), '| median pnull', chk['pnull'].median())
X.write_parquet(f'{W}/test_usin_union.parquet')
