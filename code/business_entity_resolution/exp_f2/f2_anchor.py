"""exp26/f2: France 'anchor' pairs for the FR-CE training mix, from France TEST records with structural (label-free) labels.
Positives: France test candidate pairs (exp26/mech/cands_fr_test_mx.parquet = w50 France cands) in the forensic cell
  A1 same street+number x N0 identical name tokens with the same legal form (mx_arel == 1, mx_nrel == 0), where the vendor
  has no other S1 candidate in that cell (unambiguous). Train-label evidence for the cell (unambiguous, w50 OOF rows):
  P(true) US 0.99996, India 0.99671; N1 (legal form differs) is excluded (India P(true) 0.914, not near-certain).
Negatives: for each anchor vendor, its other candidate S1 (rows with the same cand_id), top 5 by sim_e5_full; each vendor
  has <= 1 parent and S1 is deduplicated, so they are structural negatives; same-address category swaps are kept.
Groups = anchor S1 (all anchor vendors of that S1 with their negatives). Anchor S1 shuffled (seed 2026); every 5th S1 goes
to the monitor pool; training groups are taken in order while training anchor rows <= CAP of all training rows
(real train + transplant + anchor); the monitor set = the first n_train_S1 / 4 monitor-pool S1 (20% of used anchor S1).
Usage: f2_anchor.py N_OTHER_TRAIN_ROWS  -> ce/anchor_train.parquet (split train), ce/anchor_monitor.parquet (split val)"""
import sys, json, polars as pl
R = '/data/amlc'; O = f'{R}/exp26/f2'; CAP = 0.05; SEED = 2026
n_other = int(sys.argv[1]); cap = int(CAP / (1 - CAP) * n_other)
def texts(tables):
    d = pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'raw_name', 'raw_address']) for t in tables])
    a = pl.col('raw_address').fill_null('').str.strip_chars(); n = pl.col('raw_name').fill_null('').str.strip_chars()
    return d.select('entity_id', pl.when(a != '').then(n + ' | ' + a).otherwise(n).alias('text'))
fr = pl.read_parquet(f'{R}/exp26/mech/cands_fr_test_mx.parquet',
                     columns=['s1_id', 'cand_id', 'sim_e5_full', 'mx_arel', 'mx_nrel', 'mx_legal', 'mx_cat_swap'])
cell = fr.filter((pl.col('mx_arel') == 1) & (pl.col('mx_nrel') == 0))
cell = cell.with_columns(pl.len().over('cand_id').alias('n_cell'))
pos = cell.filter(pl.col('n_cell') == 1).select('s1_id', 'cand_id').with_columns(pl.lit(1.0).cast(pl.Float32).alias('label'))
st = {'france_cand_rows': fr.height, 'A1xN0_rows': cell.height, 'A1xN0_vendors_ambiguous': int((cell['n_cell'] > 1).sum()),
      'anchor_pos_pairs': pos.height, 'anchor_S1': pos['s1_id'].n_unique(), 'anchor_vendors': pos['cand_id'].n_unique()}
neg = (fr.join(pos.select('cand_id', pl.col('s1_id').alias('a_s1')), on='cand_id').filter(pl.col('s1_id') != pl.col('a_s1'))
       .with_columns(pl.col('sim_e5_full').rank('ordinal', descending=True).over('cand_id').alias('r')).filter(pl.col('r') <= 5))
st['anchor_neg_pairs'] = neg.height
st['neg_same_addr_cat_swap'] = int(((neg['mx_cat_swap'] == 1) & (neg['mx_arel'] == 1)).sum())
st['neg_same_addr_cat_swap_share'] = round(st['neg_same_addr_cat_swap'] / max(neg.height, 1), 4)
st['neg_A1_any_share'] = round(float((neg['mx_arel'] == 1).mean()), 4)
st['neg_cat_swap_any_addr_share'] = round(float((neg['mx_cat_swap'] == 1).mean()), 4)
g = pl.concat([pos.with_columns(pl.col('s1_id').alias('g')),
               neg.select('s1_id', 'cand_id', pl.lit(0.0).cast(pl.Float32).alias('label'), pl.col('a_s1').alias('g'))])
sizes = g.group_by('g').len().sort('g').sample(fraction=1.0, shuffle=True, seed=SEED).with_row_index('i')
mon_pool = sizes.filter(pl.col('i') % 5 == 0); trn_pool = sizes.filter(pl.col('i') % 5 != 0).with_columns(pl.col('len').cum_sum().alias('cum'))
trn = trn_pool.filter(pl.col('cum') <= cap).select('g')
mon = mon_pool.head(max(1, (trn.height + 3) // 4)).select('g')
t1 = texts(['t1']).rename({'entity_id': 's1_id', 'text': 'text_a'}); tv = texts(['t2', 't3']).rename({'entity_id': 'cand_id', 'text': 'text_b'})
out = {}
for name, sel, split in (('anchor_train', trn, 'train'), ('anchor_monitor', mon, 'val')):
    d = g.join(sel, on='g', how='semi').join(t1, on='s1_id').join(tv, on='cand_id')
    d = d.select('s1_id', 'cand_id', 'label', pl.lit(split).alias('split'), 'text_a', 'text_b', pl.lit(f'fr_{name}').alias('src'))
    d = d.sample(fraction=1.0, shuffle=True, seed=SEED); d.write_parquet(f'{O}/ce/{name}.parquet')
    out[name] = {'rows': d.height, 'S1_groups': sel.height, 'pos': int(d['label'].sum()), 'neg': int((d['label'] == 0).sum())}
st.update({'cap_rows': cap, 'n_other_train_rows': n_other, **out,
           'anchor_train_share_of_total_train': round(out['anchor_train']['rows'] / (out['anchor_train']['rows'] + n_other), 4)})
json.dump(st, open(f'{O}/ce/anchor_stats.json', 'w'), indent=1)
print(json.dumps(st, indent=1))
