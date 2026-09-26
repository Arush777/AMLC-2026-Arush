"""exp26/f2: France loss-breakdown proxy of a new France matching TSV vs the 0.9812 file (label-free).
  * S1 flips: empty (0.9812) -> non-empty (new), non-empty -> empty, both non-empty but different sets, identical;
  * pairs added (new only) / removed (0.9812 only) by forensic address x name cell (mx_arel x mx_nrel from
    exp26/mech/cands_fr_test_mx U filepairs_mx), with the category-swap pairs (mx_cat_swap == 1) as separate rows
    (any address, and same street+number A1).
Usage: f2_flips.py NEW.tsv [REF.tsv] [OUT.json]"""
import sys, json, polars as pl
R = '/data/amlc'; M = f'{R}/exp26/mech'
new_p = sys.argv[1]; ref_p = sys.argv[2] if len(sys.argv) > 2 else f'{R}/cmp/pf/matching_results_ce_USIN_refFR.tsv'
FXA = ['A0 vendor addr empty', 'A1 same street+number', 'A2 same street, other number', 'A3 same street, number missing',
       'A4 vendor no street, same city', 'A5 other street, same city', 'A6 other city/unknown']
FXN = ['N0 identical', 'N1 legal-only', 'N2 +1 token', 'N3 -1 token', 'N4 1 typo', 'N5 1 replaced', 'N6 2+ changes', 'N7 no shared']
fr = pl.read_parquet(f'{R}/parquet/t1.parquet', columns=['entity_id', 'country']).filter(pl.col('country').str.to_lowercase() == 'france')
fr = fr.select(pl.col('entity_id').alias('s1_id'))
def pairs(path):
    d = pl.read_csv(path, separator='\t', quote_char=None, infer_schema_length=0, truncate_ragged_lines=True)
    d = d.rename({d.columns[0]: 's1_id', d.columns[1]: 'm'}).with_columns(pl.col('s1_id').str.strip_chars(), pl.col('m').fill_null(''))
    d = d.join(fr, on='s1_id', how='semi')
    return (d.with_columns(pl.col('m').str.split(',')).explode('m').with_columns(pl.col('m').str.strip_chars().alias('cand_id'))
            .filter(pl.col('cand_id') != '').select('s1_id', 'cand_id').unique())
n, r = pairs(new_p), pairs(ref_p)
cn = n.group_by('s1_id').len().rename({'len': 'nn'}); cr = r.group_by('s1_id').len().rename({'len': 'nr'})
s = fr.join(cn, on='s1_id', how='left').join(cr, on='s1_id', how='left').with_columns(pl.col('nn').fill_null(0), pl.col('nr').fill_null(0))
nset = n.group_by('s1_id').agg(pl.col('cand_id').sort()); rset = r.group_by('s1_id').agg(pl.col('cand_id').sort().alias('rc'))
s = s.join(nset, on='s1_id', how='left').join(rset, on='s1_id', how='left')
flips = {'n_france_s1': s.height,
         'empty_ref_to_nonempty_new': int(((s['nr'] == 0) & (s['nn'] > 0)).sum()),
         'nonempty_ref_to_empty_new': int(((s['nr'] > 0) & (s['nn'] == 0)).sum()),
         'both_empty': int(((s['nr'] == 0) & (s['nn'] == 0)).sum()),
         'both_nonempty_identical': int(((s['nr'] > 0) & (s['nn'] > 0) & (s['cand_id'] == s['rc'])).sum()),
         'both_nonempty_different': int(((s['nr'] > 0) & (s['nn'] > 0) & (s['cand_id'] != s['rc'])).sum())}
mxc = pl.read_parquet(f'{M}/cands_fr_test_mx.parquet', columns=['s1_id', 'cand_id', 'mx_arel', 'mx_nrel', 'mx_cat_swap'])
mxf = pl.read_parquet(f'{M}/filepairs_mx.parquet', columns=['s1_id', 'cand_id', 'mx_arel', 'mx_nrel', 'mx_cat_swap'])
mx = pl.concat([mxc, mxf.join(mxc.select('s1_id', 'cand_id'), on=['s1_id', 'cand_id'], how='anti')]).unique(['s1_id', 'cand_id'])
add = n.join(r, on=['s1_id', 'cand_id'], how='anti').join(mx, on=['s1_id', 'cand_id'], how='left')
rem = r.join(n, on=['s1_id', 'cand_id'], how='anti').join(mx, on=['s1_id', 'cand_id'], how='left')
flips.update({'pairs_new': n.height, 'pairs_ref': r.height, 'pairs_added': add.height, 'pairs_removed': rem.height,
              'added_no_mx': int(add['mx_arel'].is_null().sum()), 'removed_no_mx': int(rem['mx_arel'].is_null().sum())})
def by_cell(d, name):
    return d.group_by('mx_arel', 'mx_nrel').len().rename({'len': name})
cells = by_cell(add, 'added').join(by_cell(rem, 'removed'), on=['mx_arel', 'mx_nrel'], how='full', coalesce=True).fill_null(0)
cells = cells.with_columns(pl.col('added').cast(pl.Int64), pl.col('removed').cast(pl.Int64)).with_columns((pl.col('added') - pl.col('removed')).alias('net')).sort('mx_arel', 'mx_nrel', nulls_last=True)
cells = cells.with_columns(pl.col('mx_arel').map_elements(lambda i: FXA[i][:2], return_dtype=pl.Utf8).fill_null('--').alias('A'),
                           pl.col('mx_nrel').map_elements(lambda i: FXN[i], return_dtype=pl.Utf8).fill_null('(no mx)').alias('N')).select('A', 'N', 'added', 'removed', 'net')
cs = {'cat_swap_any_addr': {'added': int((add['mx_cat_swap'] == 1).sum()), 'removed': int((rem['mx_cat_swap'] == 1).sum())},
      'cat_swap_A1_same_addr': {'added': int(((add['mx_cat_swap'] == 1) & (add['mx_arel'] == 1)).sum()),
                                'removed': int(((rem['mx_cat_swap'] == 1) & (rem['mx_arel'] == 1)).sum())}}
pl.Config.set_tbl_rows(80); pl.Config.set_tbl_width_chars(200)
print(f'NEW {new_p}\nREF {ref_p}'); print(json.dumps(flips, indent=1)); print('category swaps (added/removed):', json.dumps(cs))
print('pairs added / removed by address x name cell (non-cat-swap and cat-swap together; cat-swap rows above):'); print(cells)
if len(sys.argv) > 3:
    json.dump({'flips': flips, 'cat_swap': cs, 'cells': cells.to_dicts(), 'new': new_p, 'ref': ref_p}, open(sys.argv[3], 'w'), indent=1)
