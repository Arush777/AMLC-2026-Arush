"""Decode level-2 stack OOFs (l2_cal) with the team decoder + one-parent; attach p_/sel_ columns to O_pairs.parquet."""
import sys, time
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
sys.path.insert(0, '/home/arush/amlc_ws/agents/ideas/usin_lastmile_scratch')
from common import *
from dec import decode, one_parent
pairs = pl.read_parquet('/home/arush/amlc_ws/f2/data/pairs.parquet').rename({'a': 's1_id', 'b': 'cand_id'})
s1c = pl.read_csv('/home/arush/amlc_ws/raw/dataset/train/train_source1.tsv', separator='\t', quote_char=None, infer_schema=False,
                  columns=['entity_id', 'country']).rename({'entity_id': 's1_id'})
T = pl.read_parquet(f'{W}/O_pairs.parquet')
for v in sys.argv[1:]:
    t0 = time.time()
    oof = pl.read_parquet(f'{W}/box/stack/oof_{v}.parquet')
    codes = oof['s1_id'].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    pc = oof['cand_id'].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    p = oof['l2_cal'].to_numpy().astype(np.float64)
    sel, rank, ent, kb, eb = decode(codes, p)
    sel2 = one_parent(sel, pc, p)
    oof = oof.with_columns(pl.Series('sel', sel2))
    oof.select('s1_id', 'cand_id', 'label', pl.col('l2_cal').alias('cal'), 'sel', 'fold').write_parquet(f'{W}/oof_{v}.parquet')
    s1u = oof.select('s1_id').unique()
    nt = pairs.join(s1u, on='s1_id', how='semi').group_by('s1_id').agg(ntrue=pl.len())
    pp = oof.group_by('s1_id').agg(tp=(pl.col('sel') & (pl.col('label') == 1)).sum(), fp=(pl.col('sel') & (pl.col('label') == 0)).sum())
    pp = s1u.join(pp, on='s1_id', how='left').join(nt, on='s1_id', how='left').fill_null(0).join(s1c, on='s1_id', how='left')
    pp = pp.with_columns(f=pl.Series(f05(pp['tp'], pp['fp'], pp['ntrue'])))
    print(v, 'macro', round(pp['f'].mean(), 6), dict(pp.group_by('country').agg(pl.col('f').mean()).iter_rows()), f'{time.time()-t0:.0f}s', flush=True)
    k = v.lower()
    T = T.drop([c for c in (f'p_{k}', f'sel_{k}') if c in T.columns]).join(
        oof.select('s1_id', 'cand_id', pl.col('l2_cal').alias(f'p_{k}'), pl.col('sel').alias(f'sel_{k}')), on=['s1_id', 'cand_id'], how='left').with_columns(
        pl.col(f'sel_{k}').fill_null(False))
T.write_parquet(f'{W}/O_pairs.parquet')
print('O_pairs columns', T.columns)
