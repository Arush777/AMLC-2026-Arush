"""France (label-free): the general 'ours second opinion' ADD on top of F6 (usin_combo's in-domain-validated rule: our p >= 0.98,
vendor unassigned by F6). What would it add in France, and what do the additions look like (address cell, name ops, words)?"""
import sys, numpy as np, polars as pl
W = '/home/arush/amlc_ws'; P = f'{W}/agents/r2/postproc'; k = ['s1_id', 'cand_id']
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))); sg = lambda z: 1 / (1 + np.exp(-z))
A = pl.read_parquet(f'{W}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id', 'cand_id', 'cal']).rename({'cal': 'pa'})
B = pl.read_parquet(f'{W}/fv2/runs/v2_nollm/fr_pred/pair_probs.parquet', columns=['s1_id', 'cand_id', 'cal']).rename({'cal': 'pb'})
d = A.join(B, on=k)
d = d.with_columns(pl.Series('p', sg(0.8 * lg(d['pa'].to_numpy().astype(np.float64)) + 0.2 * lg(d['pb'].to_numpy().astype(np.float64)))))
f6 = pl.read_parquet(f'{W}/heur/sel_F6.parquet').select(k)
ours = pl.read_parquet(f'{P}/sel/fr_v3u.parquet').select(k)
cand = d.join(ours, on=k, how='semi').join(f6, on=k, how='anti').join(f6.select('cand_id'), on='cand_id', how='anti')
cols = ['entity_id', 'name_core', 'addr_street_number', 'addr_street', 'addr_city', 'raw_address']
S1T = pl.read_parquet(f'{W}/blocks/norm/t1.parquet', columns=cols + ['country']).filter(pl.col('country') == 'france').drop('country')
VT = pl.concat([pl.read_parquet(f'{W}/blocks/norm/{t}.parquet', columns=cols + ['country']).filter(pl.col('country') == 'france').drop('country') for t in ('t2', 't3')])
tok = lambda c: pl.col(c).fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element() != ''))
num = lambda c: pl.col(c).fill_null('').str.extract(r'(\d+)', 1).cast(pl.Int64, strict=False)
a = S1T.select(pl.col('entity_id').alias('s1_id'), tok('name_core').alias('t1'), pl.col('addr_street_number').alias('n1'), pl.col('addr_street').alias('st1'), pl.col('addr_city').alias('ci1'))
b = VT.select(pl.col('entity_id').alias('cand_id'), tok('name_core').alias('t2'), pl.col('addr_street_number').alias('n2'), pl.col('addr_street').alias('st2'), pl.col('addr_city').alias('ci2'),
              (pl.col('raw_address').fill_null('').str.strip_chars() == '').alias('noaddr'))
FILL = ['et', 'fils', 'and', 'associes', 'cie', 'services']
for thr in (0.9, 0.98, 0.995):
    x = cand.filter(pl.col('p') >= thr).join(a, on='s1_id', how='left').join(b, on='cand_id', how='left')
    x = x.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'),
                       ((pl.col('st1') == pl.col('st2')) & (pl.col('ci1') == pl.col('ci2'))).fill_null(False).alias('same_st'), (num('n2') - num('n1')).abs().alias('dn'))
    x = x.with_columns(pl.when(pl.col('noaddr')).then(pl.lit('no_addr')).when(pl.col('same_st') & (pl.col('dn') == 0)).then(pl.lit('same_addr'))
                       .when(pl.col('same_st') & pl.col('dn').is_not_null()).then(pl.lit('same_st_num_shift')).when(pl.col('same_st')).then(pl.lit('same_st_nonum'))
                       .otherwise(pl.lit('other_addr')).alias('acell'),
                       pl.when((pl.col('add').list.len() == 0) & (pl.col('drop').list.len() == 0)).then(pl.lit('identical'))
                       .when(pl.col('add').list.eval(pl.element().is_in(FILL)).list.all() & (pl.col('add').list.len() >= 1) & (pl.col('drop').list.len() <= 1)).then(pl.lit('fill_words'))
                       .when((pl.col('add').list.len() == 0)).then(pl.lit('drop_only')).otherwise(pl.lit('other_name_op')).alias('nop'))
    print(f'\n== ours-selected (v3u), F6-rejected, vendor unused by F6, blend p >= {thr}: {x.height:,} pairs')
    print(x.group_by('acell', 'nop').len().sort('len', descending=True).head(14))
    if thr == 0.98:
        print('top added words (other_name_op):', x.filter(pl.col('nop') == 'other_name_op').select(pl.col('add').explode()).group_by('add').len().sort('len', descending=True).head(15)['add'].to_list())
