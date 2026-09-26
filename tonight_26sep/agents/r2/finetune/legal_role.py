"""Is a legal-form change a DECOY marker? (label-free test, validated on labelled countries)
EXP-C showed the canonical view (legal form dropped) accepts India decoys that differ only by 'Public Limited' vs 'Pvt Ltd'.
Test (same idea as judges.md F6): among pairs with an IDENTICAL core name and a house number on both sides, compare the
decoy signature (vendor house number = S1 number + k, k in {1,2,3,4,5,7,9,11,13,21}) between pairs whose legal form is
unchanged and pairs whose legal form changed. ratio = P(signature | legal change) / P(signature | legal same).
Labelled countries (India/US rehearsal LLM pairs) also report P(true). France (fr_test LLM pairs) is label-free."""
import glob, polars as pl
H = '/home/arush/amlc_ws/hf/hub'; N = '/home/arush/amlc_ws/blocks/norm'; N2 = '/home/arush/amlc_ws/f2/norm_v2'
K = [1, 2, 3, 4, 5, 7, 9, 11, 13, 21]
def attach(pairs, s1_tabs, v_tabs, root):
    cols = ['entity_id', 'name_core', 'name_legal', 'addr_street_number']
    a = pl.concat([pl.scan_parquet(f'{root}/{t}.parquet').select(cols).join(pairs.select(pl.col('s1_id').alias('entity_id')).unique().lazy(), on='entity_id', how='semi') for t in s1_tabs]).collect().unique('entity_id')
    b = pl.concat([pl.scan_parquet(f'{root}/{t}.parquet').select(cols).join(pairs.select(pl.col('cand_id').alias('entity_id')).unique().lazy(), on='entity_id', how='semi') for t in v_tabs]).collect().unique('entity_id')
    a = a.rename({'entity_id': 's1_id', 'name_core': 'core_s', 'name_legal': 'leg_s', 'addr_street_number': 'num_s'})
    b = b.rename({'entity_id': 'cand_id', 'name_core': 'core_v', 'name_legal': 'leg_v', 'addr_street_number': 'num_v'})
    return pairs.join(a, on='s1_id', how='left').join(b, on='cand_id', how='left')
def table(d, tag, labelled):
    d = d.filter((pl.col('core_s') == pl.col('core_v')) & (pl.col('core_s').fill_null('') != ''))
    ns, nv = pl.col('num_s').cast(pl.Int64, strict=False), pl.col('num_v').cast(pl.Int64, strict=False)
    d = d.filter(ns.is_not_null() & nv.is_not_null()).with_columns((nv - ns).alias('dn'))
    ls, lv = pl.col('leg_s').fill_null(''), pl.col('leg_v').fill_null('')
    d = d.with_columns(pl.when(ls == lv).then(pl.lit('legal_same')).when(lv == '').then(pl.lit('vendor_drops_legal'))
                       .when(ls == '').then(pl.lit('vendor_adds_legal')).otherwise(pl.lit('legal_changed')).alias('legal_rel'),
                       pl.col('dn').is_in(K).alias('sig'), (pl.col('dn') == 0).alias('same_no'))
    agg = [pl.len().alias('n'), pl.col('sig').mean().round(4).alias('P_sig'), pl.col('same_no').mean().round(4).alias('P_same_no')]
    if labelled:
        agg += [pl.col('label').mean().round(3).alias('P_true'), pl.col('label').filter(pl.col('sig')).mean().round(3).alias('P_true|sig'),
                pl.col('label').filter(pl.col('same_no')).mean().round(3).alias('P_true|same_no')]
    g = d.group_by('legal_rel').agg(agg).sort('legal_rel')
    base = g.filter(pl.col('legal_rel') == 'legal_same')['P_sig'][0]
    print(f'\n== {tag} (identical core name, numbers on both sides)'); print(g.with_columns((pl.col('P_sig') / base).round(2).alias('sig_ratio')))
    top = (d.filter(pl.col('legal_rel') == 'legal_changed').group_by('leg_s', 'leg_v').agg(agg).filter(pl.col('n') >= 300)
           .with_columns((pl.col('P_sig') / base).round(2).alias('sig_ratio')).sort('n', descending=True).head(12))
    print(top)
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_cols(12); pl.Config.set_tbl_width_chars(220)
sc = pl.read_parquet(glob.glob(f'{H}/datasets--Arushhh--xw-q35/snapshots/58c72b988d*/data/loco_score_IN.parquet')[0], columns=['s1_id', 'cand_id'])
lab = pl.read_parquet('/home/arush/amlc_ws/box/exp26/q35/Q_India/oof.parquet', columns=['s1_id', 'cand_id', 'label', 'fold'])
r = attach(sc.join(lab, on=['s1_id', 'cand_id']), ['s1'], ['s2', 's3'], N)
table(r.filter(pl.col('fold') == -1), 'INDIA (labels)', True); table(r.filter(pl.col('fold') >= 0), 'US (labels)', True)
ft = pl.read_parquet(glob.glob(f'{H}/datasets--Arushhh--xw-q4d/snapshots/*/data/fr_test.parquet')[0], columns=['s1_id', 'cand_id'])
table(attach(ft, ['t1'], ['t2', 't3'], N2), 'FRANCE test (label-free)', False)
