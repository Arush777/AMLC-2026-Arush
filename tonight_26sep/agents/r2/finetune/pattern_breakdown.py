"""Where are the remaining errors? Generator-pattern breakdown of FP / FN for a LOCO run (India = unseen, US = in-domain OOF).
Evidence for 'hard-negative mining' (are FPs in cells the labels call ~0% true?) and for 'more in-domain training'
(how much of the in-domain error is 1/k-ambiguous?). Read-only; decoder = judges_scratch harness (exact port).
usage: pattern_breakdown.py <oof.parquet> <scores.parquet (s1_id,cand_id,ce_logit)> <tag>"""
import sys, polars as pl, numpy as np
sys.path.insert(0, '/home/arush/amlc_ws/agents/ideas/judges_scratch')
import harness  # noqa: E402
oof_p, sc_p, tag = sys.argv[1:4]; N = '/home/arush/amlc_ws/blocks/norm'
gt_all = pl.read_parquet(harness.GT).rename({'a': 's1_id', 'b': 'cand_id'})
oof = pl.read_parquet(oof_p, columns=['s1_id', 'cand_id', 'label', 'cal', 'fold'])
sc = pl.read_parquet(sc_p)
def decode(df):
    s1 = df.select('s1_id').unique(); ntrue = gt_all.join(s1, on='s1_id', how='semi').group_by('s1_id').agg(pl.len().alias('n_true'))
    df = df.with_columns(pl.col('s1_id').cast(pl.Categorical).to_physical().alias('s1c'))
    out, sel, f = harness.evaluate(df, ntrue, 'cal', n_jobs=8, return_sel=True)
    return out, df.drop('s1c').with_columns(pl.Series('sel', sel))
parts = []
for name, flt in (('india_unseen', pl.col('fold') == -1), ('us_oof', pl.col('fold') >= 0)):
    out, d = decode(oof.filter(flt)); print(tag, name, out, flush=True)
    parts.append(d.with_columns(pl.lit(name).alias('part')))
d = pl.concat(parts)
# keep rows that matter: LLM-scored rows, selected rows, true rows
d = d.join(sc, on=['s1_id', 'cand_id'], how='left').filter(pl.col('ce_logit').is_not_null() | pl.col('sel') | (pl.col('label') == 1))
cols = ['entity_id', 'name_translit_tokens', 'addr_street', 'addr_street_number', 'raw_address']
s1 = pl.scan_parquet(f'{N}/s1.parquet').select(cols).join(d.select(pl.col('s1_id').alias('entity_id')).unique().lazy(), on='entity_id', how='semi').collect()
vv = pl.concat([pl.scan_parquet(f'{N}/{t}.parquet').select(cols).join(d.select(pl.col('cand_id').alias('entity_id')).unique().lazy(), on='entity_id', how='semi') for t in ('s2', 's3')]).collect()
s1 = s1.unique('entity_id').rename({c: f'{c}_s' for c in cols if c != 'entity_id'}).rename({'entity_id': 's1_id'})
vv = vv.unique('entity_id').rename({c: f'{c}_v' for c in cols if c != 'entity_id'}).rename({'entity_id': 'cand_id'})
d = d.join(s1, on='s1_id', how='left').join(vv, on='cand_id', how='left')
S, V = pl.col('name_translit_tokens_s').list.unique(), pl.col('name_translit_tokens_v').list.unique()
d = d.with_columns(S.list.len().alias('ns'), V.list.len().alias('nv'), S.list.set_intersection(V).list.len().alias('ni'))
name_rel = (pl.when((pl.col('ni') == pl.col('ns')) & (pl.col('ni') == pl.col('nv'))).then(pl.lit('identical'))
            .when((pl.col('ni') == pl.col('ns')) & (pl.col('nv') > pl.col('ns'))).then(pl.lit('added'))
            .when((pl.col('ni') == pl.col('nv')) & (pl.col('ns') > pl.col('nv'))).then(pl.lit('dropped'))
            .when((pl.col('ns') == pl.col('nv')) & (pl.col('ni') == pl.col('ns') - 1) & (pl.col('ni') >= 1)).then(pl.lit('swap1'))
            .when(pl.col('ni') == 0).then(pl.lit('no_shared')).otherwise(pl.lit('other')))
ss, sv = pl.col('addr_street_s').fill_null(''), pl.col('addr_street_v').fill_null('')
street_rel = pl.when(pl.col('raw_address_v').fill_null('').str.strip_chars() == '').then(pl.lit('vendor_addr_empty')).when((ss != '') & (ss == sv)).then(pl.lit('same_street')) \
    .when((ss == '') | (sv == '')).then(pl.lit('street_unk')).otherwise(pl.lit('diff_street'))
ns_, nv_ = pl.col('addr_street_number_s').cast(pl.Int64, strict=False), pl.col('addr_street_number_v').cast(pl.Int64, strict=False)
num_rel = pl.when(ns_.is_null() | nv_.is_null()).then(pl.lit('num_unk')).when(ns_ == nv_).then(pl.lit('num_same')) \
    .when((nv_ - ns_).abs() <= 21).then(pl.lit('num_shift<=21')).otherwise(pl.lit('num_far'))
d = d.with_columns(name_rel.alias('name_rel'), street_rel.alias('street_rel'), num_rel.alias('num_rel'))
d = d.with_columns(pl.when(pl.col('street_rel') == 'vendor_addr_empty').then(pl.lit('-')).otherwise(pl.col('num_rel')).alias('num_rel'))
d = d.with_columns((pl.col('sel') & (pl.col('label') == 0)).alias('fp'), (~pl.col('sel') & (pl.col('label') == 1)).alias('fn'))
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_cols(20); pl.Config.set_tbl_width_chars(260)
for part in ('india_unseen', 'us_oof'):
    x = d.filter(pl.col('part') == part)
    g = (x.group_by('street_rel', 'num_rel', 'name_rel').agg(
            pl.len().alias('n_rows'), pl.col('label').mean().round(3).alias('P_true'),
            pl.col('ce_logit').filter(pl.col('label') == 1).median().round(2).alias('llm_med_true'),
            pl.col('ce_logit').filter(pl.col('label') == 0).median().round(2).alias('llm_med_false'),
            pl.col('sel').sum().alias('sel'), pl.col('fp').sum().alias('FP'), pl.col('fn').sum().alias('FN'))
         .sort('FP', descending=True))
    tot_fp, tot_fn = int(x['fp'].sum()), int(x['fn'].sum())
    print(f'\n== {tag} {part}: FP {tot_fp}, FN {tot_fn} (FN incl. true pairs outside the LLM-scored subset that are in candidates)')
    print(g.filter((pl.col('FP') >= 20) | (pl.col('FN') >= 150)).with_columns((pl.col('FP') / tot_fp).round(3).alias('FP_share'), (pl.col('FN') / tot_fn).round(3).alias('FN_share')))
d.select('part', 's1_id', 'cand_id', 'label', 'sel', 'cal', 'ce_logit', 'street_rel', 'num_rel', 'name_rel').write_parquet(f'/home/arush/amlc_ws/agents/r2/finetune/loco/patterns_{tag}.parquet')
