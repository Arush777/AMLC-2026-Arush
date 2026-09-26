"""exp26/f2 F2.1 (box): France transplant v2c rows for the FR-CE fine-tune.
tp_fr_v2c.parquet (same source pairs / real labels / splits as v2), filtered on cell_ok from fid_v2c.parquet (NOT on
shift_ok), then the training rows (split 'train') are resampled toward the REAL France candidate cell weights, as in
exp26/transplant_v2/code/v2_av2.py: cell = arel[:2] | nrel_tt[:2] of real France test candidate pairs rank_e5_full 1..10
(all of them, exp26/forensics/france_pairs_cat.parquet) vs arel_t[:2] | tt_t[:2] of the synthetic pair (fid_v2c).
Total transplant rows = CAP of (real train + transplant) = 0.30 / 0.70 x real train rows (same cap as the delivered model).
Guard: a synthetic row is repeated at most MULT (5) times; the weight a capped cell cannot reach is redistributed to the other
cells in proportion to their real weight (iteratively). Duplication is spread evenly (all rows k times + a random remainder).
Held-out France slice: split 'val' rows with cell_ok (not resampled).
-> ce/extra_fr_v2c.parquet, ce/val_fr_v2c.parquet, ce/v2c_cells.csv, ce/v2c_stats.json"""
import json, numpy as np, polars as pl
R = '/data/amlc'; O = f'{R}/exp26/f2/ce'; V = f'{R}/exp26/transplant_v2'; CAP = 0.30; MULT = 5; SEED = 2026
n_real = pl.read_parquet(f'{R}/ce/train_pairs.parquet', columns=['split']).filter(pl.col('split') == 'train').height
total = int(CAP / (1 - CAP) * n_real)
rc = (pl.scan_parquet(f'{R}/dense_w50/test_cands_scored.parquet').filter((pl.col('country') == 'france') & pl.col('rank_e5_full').is_between(1, 10))
      .select('s1_id', 'cand_id').collect())
fc = pl.scan_parquet(f'{R}/exp26/forensics/france_pairs_cat.parquet').select('s1_id', 'cand_id', 'arel', 'nrel_tt').collect()
rp = rc.join(fc, on=['s1_id', 'cand_id'], how='inner').with_columns((pl.col('arel').str.slice(0, 2) + '|' + pl.col('nrel_tt').str.slice(0, 2)).alias('cell'))
w = rp.group_by('cell').len().with_columns((pl.col('len') / rp.height).alias('w_real')).select('cell', 'w_real')
d = pl.read_parquet(f'{V}/tp_fr_v2c.parquet').join(
    pl.read_parquet(f'{V}/fid_v2c.parquet', columns=['s1_id', 'cand_id', 'arel_t', 'tt_t', 'cell_ok']), on=['s1_id', 'cand_id'], how='left')
st = {'v2c_rows': d.height, 'fid_matched': int(d['cell_ok'].is_not_null().sum()), 'cell_ok_rows': int(d['cell_ok'].fill_null(False).sum()),
      'real_rank10_pairs': rc.height, 'real_pairs_with_cell': rp.height, 'real_train_rows': n_real, 'transplant_total': total, 'mult_cap': MULT}
d = d.filter(pl.col('cell_ok').fill_null(False)).with_columns((pl.col('arel_t').str.slice(0, 2) + '|' + pl.col('tt_t').str.slice(0, 2)).alias('cell'))
d = d.select('s1_id', 'cand_id', pl.col('label').cast(pl.Float32), 'split', 'text_a', 'text_b', ('v2c_' + pl.col('src')).alias('src'), 'cell')
tr, va = d.filter(pl.col('split') == 'train'), d.filter(pl.col('split') == 'val')
cs = tr.group_by('cell').agg(pl.len().alias('n_syn'), pl.col('label').mean().alias('p_syn')).join(w, on='cell', how='full', coalesce=True).fill_null(0)
cs = cs.filter(pl.col('w_real') > 0)  # synthetic cells absent from real candidates get no rows
cells = cs['cell'].to_list(); wr = dict(zip(cells, cs['w_real'].to_list())); ns = dict(zip(cells, cs['n_syn'].to_list()))
wr = {c: v for c, v in wr.items() if ns[c] > 0}; s = sum(wr.values()); wr = {c: v / s for c, v in wr.items()}
alloc = {c: 0.0 for c in wr}; left = float(total); free = set(wr)
while left > 0.5 and free:
    ws = sum(wr[c] for c in free); capped = set()
    for c in list(free):
        add = left * wr[c] / ws; room = MULT * ns[c] - alloc[c]
        if add >= room: alloc[c] += room; capped.add(c)
        else: alloc[c] += add
    left = total - sum(alloc.values()); free -= capped
    if not capped: break
rng = np.random.default_rng(SEED); parts = []
for c, a in alloc.items():
    a = int(round(a)); g = tr.filter(pl.col('cell') == c); n = g.height
    k, r = divmod(a, n)
    idx = np.concatenate([np.tile(np.arange(n), k), rng.choice(n, r, replace=False)]) if a else np.zeros(0, dtype=np.int64)
    parts.append(g[idx])
x = pl.concat(parts).sample(fraction=1.0, shuffle=True, seed=SEED)
tab = (x.group_by('cell').len().rename({'len': 'n_out'}).join(cs.select('cell', 'w_real', 'n_syn', 'p_syn'), on='cell', how='full', coalesce=True)
       .fill_null(0).with_columns((pl.col('n_out') / x.height).alias('w_out'), (pl.col('n_syn') / tr.height).alias('w_syn_before'),
                                  (pl.col('n_out') / pl.col('n_syn')).round(2).alias('mult')).sort('w_real', descending=True))
tv_before = 0.5 * float((tab['w_syn_before'] - tab['w_real']).abs().sum()); tv_after = 0.5 * float((tab['w_out'] - tab['w_real']).abs().sum())
mult_row = x.group_by('s1_id', 'cand_id').len()['len']
st.update({'train_rows_cell_ok': tr.height, 'val_rows_cell_ok': va.height, 'out_rows': x.height, 'unique_pairs_out': int(mult_row.len()),
           'max_row_multiplicity': int(mult_row.max()), 'rows_in_capped_cells': int(tab.filter(pl.col('mult') >= MULT - 0.01)['n_out'].sum()),
           'label_share_out': round(float(x['label'].mean()), 4), 'label_share_cell_ok_train': round(float(tr['label'].mean()), 4),
           'tv_distance_to_real_before': round(tv_before, 4), 'tv_distance_to_real_after': round(tv_after, 4),
           'share_of_combined_train': round(x.height / (x.height + n_real), 4)})
x.drop('cell').write_parquet(f'{O}/extra_fr_v2c.parquet'); va.drop('cell').write_parquet(f'{O}/val_fr_v2c.parquet')
tab.write_csv(f'{O}/v2c_cells.csv'); json.dump(st, open(f'{O}/v2c_stats.json', 'w'), indent=1)
pl.Config.set_tbl_rows(50); print(tab.with_columns(pl.col(pl.Float64).round(4))); print(json.dumps(st, indent=1))
