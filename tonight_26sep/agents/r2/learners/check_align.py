import polars as pl, numpy as np, pyarrow.feather as pf, time
t=time.time()
F='/home/arush/amlc_ws/box/exp26/cotrain/feats_q35.feather'
f=pl.from_arrow(pf.read_table(F, columns=['s1_id','cand_id','country','sim_ce','sim_ce_rank','sim_ce_gap','c_p_n','is_s2']))
print('feats',f.shape, time.time()-t)
for name,p in [('A','/home/arush/amlc_ws/gates/noise/R/exp26/noise/out_A/oof.parquet'),
               ('base','/home/arush/amlc_ws/gates/noise/R/exp26/noise/out_base/oof.parquet'),
               ('Q','/home/arush/amlc_ws/box/exp26/q35/Q_India/oof.parquet'),
               ('noLLM','/home/arush/amlc_ws/box/exp26/q35/loco_dense_India_oof.parquet')]:
    o=pl.read_parquet(p)
    same = (o.height==f.height) and bool((o['s1_id']==f['s1_id']).all()) and bool((o['cand_id']==f['cand_id']).all())
    print(name, o.shape, o.columns, 'same order as feats:', same, 'folds', o['fold'].value_counts().sort('fold').to_dicts())
    print('   label mean', o['label'].mean(), 'raw null', o['raw'].null_count(), 'cal nan', o['cal'].is_nan().sum())
print(f.group_by('country').len())
print('sim_ce scored rows', (f['sim_ce']>=0).sum(), 'by country', f.filter(pl.col('sim_ce')>=0).group_by('country').len())
