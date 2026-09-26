"""EXP-F data (France route, only used if EXP-C passes): canonical-view texts for a US+IN judge and the France-route tables.
View = EXP-C view (name_translit | addr_tokens_translit) + one France-safe state rule: a trailing recognised département
(addr_district) or région (addr_state) is removed from the address tokens and the canonical addr_state (norm_v2 région
fill) is appended, so 'rue x lille nord' and 'rue x lille' both read 'rue x lille hauts de france' like the S1.
For US/IN records the rule is (checked) almost always a no-op, because their tokens already end with the canonical state.
Sources: f2/norm_v2/{s1,s2,s3} (train) and {t1,t2,t3} (test).
Writes data/fr_canon_train.parquet (ce/train_pairs split=train, first 500k = xw-q35-pr's training rows, same order),
data/fr_canon_val.parquet (ce/train_pairs split=val as vset real_usin), data/fr_canon_w50_oof.parquet, data/fr_canon_fr_test.parquet."""
import glob, sys, time, polars as pl
T0 = time.time(); D = '/home/arush/amlc_ws/agents/r2/finetune/data'; N = '/home/arush/amlc_ws/f2/norm_v2'; H = '/home/arush/amlc_ws/hf/hub'
def log(*a): print(f'[+{time.time() - T0:5.0f}s]', *a, flush=True)
CHECK_ONLY = len(sys.argv) > 1 and sys.argv[1] == 'check'
def canon(tables, ids):
    cols = ['entity_id', 'country', 'raw_name', 'name_core', 'name_translit', 'addr_tokens_translit', 'addr_state', 'addr_district']
    d = pl.concat([pl.scan_parquet(f'{N}/{t}.parquet').select(cols).join(ids.lazy(), on='entity_id', how='semi') for t in tables]).collect()
    d = d.unique('entity_id', keep='first')
    nt = pl.col('name_translit').fill_null('').str.strip_chars(); nc = pl.col('name_core').fill_null('').str.strip_chars()
    rn = pl.col('raw_name').fill_null('').str.to_lowercase().str.strip_chars()
    name = pl.when(nt != '').then(nt).when(nc != '').then(nc).otherwise(rn)
    a0 = pl.col('addr_tokens_translit').list.join(' ').fill_null('').str.strip_chars()
    st = pl.col('addr_state').fill_null('').str.strip_chars(); di = pl.col('addr_district').fill_null('').str.strip_chars()
    d = d.with_columns(a0.alias('a0'), st.alias('st'), di.alias('di'), name.alias('nm'))
    # strip a trailing district, then a trailing state, then append the canonical state
    a1 = pl.when((pl.col('di') != '') & pl.col('a0').str.ends_with(pl.col('di'))).then(
        pl.col('a0').str.slice(0, pl.col('a0').str.len_chars() - pl.col('di').str.len_chars()).str.strip_chars()).otherwise(pl.col('a0'))
    d = d.with_columns(a1.alias('a1'))
    a2 = pl.when((pl.col('st') != '') & pl.col('a1').str.ends_with(pl.col('st'))).then(
        pl.col('a1').str.slice(0, pl.col('a1').str.len_chars() - pl.col('st').str.len_chars()).str.strip_chars()).otherwise(pl.col('a1'))
    d = d.with_columns(a2.alias('a2'))
    addr = pl.when(pl.col('st') != '').then(pl.concat_str([pl.col('a2'), pl.col('st')], separator=' ').str.strip_chars()).otherwise(pl.col('a2'))
    d = d.with_columns(addr.alias('addr'))
    d = d.with_columns(pl.when(pl.col('addr') != '').then(pl.col('nm') + pl.lit(' | ') + pl.col('addr')).otherwise(pl.col('nm')).alias('text'),
                       pl.when(pl.col('a0') != '').then(pl.col('nm') + pl.lit(' | ') + pl.col('a0')).otherwise(pl.col('nm')).alias('text_c'))
    ch = d.group_by('country').agg(pl.len(), (pl.col('text') != pl.col('text_c')).mean().round(4).alias('changed_by_state_rule'))
    log('canon', tables, 'records', d.height, 'of', ids.height, ch.sort('country').to_dicts())
    return d
ce = pl.read_parquet(glob.glob(f'{H}/datasets--Arushhh--amlc-work/snapshots/*/ce/train_pairs.parquet')[0], columns=['s1_id', 'cand_id', 'label', 'split'])
tr = ce.filter(pl.col('split') == 'train').head(500_000); va = ce.filter(pl.col('split') == 'val')
w = pl.read_parquet(glob.glob(f'{H}/datasets--Arushhh--xw-q4d/snapshots/*/data/w50_oof.parquet')[0], columns=['s1_id', 'cand_id'])
ft = pl.read_parquet(glob.glob(f'{H}/datasets--Arushhh--xw-q4d/snapshots/*/data/fr_test.parquet')[0], columns=['s1_id', 'cand_id'])
log('rows', tr.height, va.height, w.height, ft.height)
if CHECK_ONLY:
    s = ft.head(20000); a = canon(['t1'], s.select(pl.col('s1_id').alias('entity_id')).unique()); b = canon(['t2', 't3'], s.select(pl.col('cand_id').alias('entity_id')).unique())
    for r in b.filter(pl.col('text') != pl.col('text_c')).head(6).select('text_c', 'text').to_dicts() + a.head(3).select('text_c', 'text').to_dicts(): log(r)
    s = tr.head(20000); b = canon(['s2', 's3'], s.select(pl.col('cand_id').alias('entity_id')).unique())
    for r in b.filter(pl.col('text') != pl.col('text_c')).head(6).select('country', 'text_c', 'text').to_dicts(): log(r)
    raise SystemExit
trn = pl.concat([tr.select('s1_id', 'cand_id'), va.select('s1_id', 'cand_id'), w]); s1a = canon(['s1'], trn.select(pl.col('s1_id').alias('entity_id')).unique()).select(pl.col('entity_id').alias('s1_id'), pl.col('text').alias('text_a'))
vb = canon(['s2', 's3'], trn.select(pl.col('cand_id').alias('entity_id')).unique()).select(pl.col('entity_id').alias('cand_id'), pl.col('text').alias('text_b'))
t1a = canon(['t1'], ft.select(pl.col('s1_id').alias('entity_id')).unique()).select(pl.col('entity_id').alias('s1_id'), pl.col('text').alias('text_a'))
tvb = canon(['t2', 't3'], ft.select(pl.col('cand_id').alias('entity_id')).unique()).select(pl.col('entity_id').alias('cand_id'), pl.col('text').alias('text_b'))
def attach(df, a, b):
    o = df.join(a, on='s1_id', how='left').join(b, on='cand_id', how='left')
    miss = o.select(pl.col('text_a').is_null().sum(), pl.col('text_b').is_null().sum()).row(0); assert miss == (0, 0), miss
    return o
attach(tr, s1a, vb).write_parquet(f'{D}/fr_canon_train.parquet')
attach(va, s1a, vb).with_columns(pl.lit('real_usin').alias('vset')).write_parquet(f'{D}/fr_canon_val.parquet')
attach(w, s1a, vb).write_parquet(f'{D}/fr_canon_w50_oof.parquet')
x = attach(ft, t1a, tvb); x.write_parquet(f'{D}/fr_canon_fr_test.parquet')
for r in x.head(4).to_dicts(): log(r)
log('BUILD_FR_DONE')
