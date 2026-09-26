"""exp26/transplant fidelity check: does the transplant keep the pair's OPERATION? Re-normalise the source pair (source
country) and the transplanted pair (target country) with src.normalize, categorise both with the forensics cells
(exp26/forensics/fx.categorize: address relation arel x name relation nrel / nrel_tt) and report how often the cell is
preserved, overall, by label and per source cell. Usage: tp_fidelity.py TRANSPLANT.parquet SRC TGT N OUT_CSV"""
import sys, time
sys.path.insert(0, '/data/amlc/exp26/forensics'); sys.path.insert(0, '/data/amlc/code')
import polars as pl
from fx import prep, categorize, join_pairs
from src.normalize import normalize_record

T0 = time.time()
inp, src, tgt, n, out_csv = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
d = pl.read_parquet(inp).sample(n, seed=5) if n else pl.read_parquet(inp)
d = d.with_row_index('i')


def recs(names, addrs, country, prefix):
    rows = []
    for i, (nm, ad) in enumerate(zip(names, addrs)):
        r = normalize_record(nm or '', ad or '', country)
        rows.append({'entity_id': f'{prefix}{i}', 'country': country, 'raw_name': nm or '', 'raw_address': ad or '',
                     'name_translit_tokens': r['name_tokens'], 'name_legal': r['name_legal'],
                     'name_is_domain_form': r['name_is_domain_form'], 'name_has_indic_script': r['name_has_indic_script'],
                     'addr_street_number': r['addr_street_number'], 'addr_street': r['addr_street'], 'addr_city': r['addr_city'],
                     'addr_state': r['addr_state'], 'addr_district': r['addr_district'], 'addr_numbers': r['addr_numbers'],
                     'addr_tokens': r['addr_tokens'], 'addr_localities': r['addr_localities']})
    return pl.DataFrame(rows, infer_schema_length=None)


res = {}
for tag, cols, ctry in (('src', ('n1', 'a1', 'n2', 'a2'), src), ('tgt', ('tn1', 'ta1', 'tn2', 'ta2'), tgt)):
    L = recs(d[cols[0]].to_list(), d[cols[1]].to_list(), ctry, 'a')
    V = recs(d[cols[2]].to_list(), d[cols[3]].to_list(), ctry, 'b')
    P = pl.DataFrame({'s1_id': [f'a{i}' for i in range(d.height)], 'cand_id': [f'b{i}' for i in range(d.height)]})
    C = categorize(join_pairs(P, prep(L.lazy()).collect(), prep(V.lazy()).collect()))
    res[tag] = C.select('arel', 'nrel', 'nrel_tt', 'num_shift', 'same_num')
    print(tag, 'categorised', C.height, f'{time.time() - T0:.0f}s', flush=True)
s, t = res['src'], res['tgt']
cmp = pl.DataFrame({'label': d['label'], 'arel_s': s['arel'], 'arel_t': t['arel'], 'nrel_s': s['nrel'], 'nrel_t': t['nrel'],
                    'tt_s': s['nrel_tt'], 'tt_t': t['nrel_tt'], 'shift_s': s['num_shift'], 'shift_t': t['num_shift']})
cmp = cmp.with_columns((pl.col('arel_s') == pl.col('arel_t')).alias('arel_ok'), (pl.col('nrel_s') == pl.col('nrel_t')).alias('nrel_ok'),
                       (pl.col('tt_s') == pl.col('tt_t')).alias('tt_ok'),
                       ((pl.col('shift_s') == pl.col('shift_t')) | (pl.col('shift_s').is_null() & pl.col('shift_t').is_null())).alias('shift_ok'))
cmp = cmp.with_columns((pl.col('arel_ok') & pl.col('tt_ok')).alias('cell_ok'))
print('OVERALL preserved: arel %.3f  nrel %.3f  nrel_tt %.3f  arel x nrel_tt %.3f  number shift %.3f' % tuple(
    cmp.select(pl.col(c).mean() for c in ('arel_ok', 'nrel_ok', 'tt_ok', 'cell_ok', 'shift_ok')).row(0)))
print(cmp.group_by('label').agg(pl.len(), *[pl.col(c).mean().round(3) for c in ('arel_ok', 'nrel_ok', 'tt_ok', 'cell_ok')]).sort('label'))
g = cmp.group_by('arel_s', 'tt_s').agg(pl.len().alias('n'), pl.col('label').mean().round(3).alias('p_true'),
                                        pl.col('cell_ok').mean().round(3).alias('cell_kept'),
                                        pl.col('arel_t').mode().first().alias('arel_t_mode'), pl.col('tt_t').mode().first().alias('tt_t_mode')).sort('n', descending=True)
pl.Config.set_tbl_rows(40); pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(40)
print(g.head(30))
g.write_csv(out_csv)
# P(true | cell) in source vs transplant (the label rate per operation cell must be the SOURCE's, by construction)
a = cmp.group_by('arel_s', 'tt_s').agg(pl.len().alias('n_src'), pl.col('label').mean().alias('p_src')).rename({'arel_s': 'arel', 'tt_s': 'tt'})
b = cmp.group_by('arel_t', 'tt_t').agg(pl.len().alias('n_tgt'), pl.col('label').mean().alias('p_tgt')).rename({'arel_t': 'arel', 'tt_t': 'tt'})
ab = a.join(b, on=['arel', 'tt'], how='full', coalesce=True).sort('n_src', descending=True, nulls_last=True)
print('P(true | cell): source cells vs transplanted cells'); print(ab.head(25))
