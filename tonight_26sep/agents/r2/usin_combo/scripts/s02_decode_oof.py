"""Decode our OOFs (CE model lgb_dense_ft_ce = the model with test predictions; LLM model usin_llm) with the team's
exact expected-F0.5 decoder + one-parent rule; write work/oof_{name}.parquet (s1_id, cand_id, label, cal, sel, fold)
and print macro F0.5 per country (check vs metrics.json)."""
import os, sys, time, json
os.environ.setdefault('POLARS_MAX_THREADS', '8')
import numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/ideas/usin_lastmile_scratch')
from dec import decode, one_parent, f05
W = '/home/arush/amlc_ws/agents/r2/usin_combo/work'
pairs = pl.read_parquet('/home/arush/amlc_ws/f2/data/pairs.parquet').rename({'a': 's1_id', 'b': 'cand_id'})
s1c = pl.read_csv('/home/arush/amlc_ws/raw/dataset/train/train_source1.tsv', separator='\t', quote_char=None, infer_schema=False,
                  columns=['entity_id', 'country']).rename({'entity_id': 's1_id'})
for name in sys.argv[1:]:
    t0 = time.time()
    oof = pl.read_parquet(f'{W}/box/{name}/oof.parquet')
    codes = oof['s1_id'].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    pc = oof['cand_id'].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    p = oof['cal'].to_numpy().astype(np.float64)
    sel, rank, ent, kb, eb = decode(codes, p)
    sel2 = one_parent(sel, pc, p)
    oof = oof.with_columns(pl.Series('sel', sel2), pl.Series('sel_nop', sel))
    oof.write_parquet(f'{W}/oof_{name}.parquet')
    s1u = oof.select('s1_id').unique()
    nt = pairs.join(s1u, on='s1_id', how='semi').group_by('s1_id').agg(ntrue=pl.len())
    pp = oof.group_by('s1_id').agg(tp=(pl.col('sel') & (pl.col('label') == 1)).sum(), fp=(pl.col('sel') & (pl.col('label') == 0)).sum())
    pp = s1u.join(pp, on='s1_id', how='left').join(nt, on='s1_id', how='left').fill_null(0).join(s1c, on='s1_id', how='left')
    pp = pp.with_columns(f=pl.Series(f05(pp['tp'], pp['ntrue'] - pp['tp'], pp['fp'], pp['ntrue'])))
    print(name, 'S1', pp.height, 'macro', round(pp['f'].mean(), 6), dict(pp.group_by('country').agg(pl.col('f').mean()).iter_rows()),
          f'{time.time()-t0:.0f}s', flush=True)
    m = json.load(open(f'{W}/box/{name}/metrics.json'))['results']['kfold_oof']
    print('   metrics.json macro', m['macro_f05'])
