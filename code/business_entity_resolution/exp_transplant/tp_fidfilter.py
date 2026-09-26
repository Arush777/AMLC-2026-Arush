"""exp26/transplant: per-pair fidelity flag for a whole transplant file. Each pair is re-normalised twice (source pair
with the source country, transplanted pair with the target country) and categorised with fx cells; cell_ok = the
address relation (arel) and the typo-tolerant name relation (nrel_tt) are unchanged, shift_ok = same house-number
shift. Usage: tp_fidfilter.py TRANSPLANT.parquet OUT.parquet SRC TGT WORKERS"""
import sys, time
import multiprocessing as mp
import polars as pl

T0 = time.time()


def _cells(args):
    sys.path.insert(0, '/data/amlc/exp26/forensics'); sys.path.insert(0, '/data/amlc/code')
    from fx import prep, categorize, join_pairs
    from src.normalize import normalize_record
    rows, cols, ctry = args
    def recs(names, addrs, prefix):
        out = []
        for i, (nm, ad) in enumerate(zip(names, addrs)):
            r = normalize_record(nm or '', ad or '', ctry)
            out.append({'entity_id': f'{prefix}{i}', 'country': ctry, 'raw_name': nm or '', 'raw_address': ad or '',
                        'name_translit_tokens': r['name_tokens'], 'name_legal': r['name_legal'],
                        'name_is_domain_form': r['name_is_domain_form'], 'name_has_indic_script': r['name_has_indic_script'],
                        'addr_street_number': r['addr_street_number'], 'addr_street': r['addr_street'], 'addr_city': r['addr_city'],
                        'addr_state': r['addr_state'], 'addr_district': r['addr_district'], 'addr_numbers': r['addr_numbers'],
                        'addr_tokens': r['addr_tokens'], 'addr_localities': r['addr_localities']})
        return pl.DataFrame(out, infer_schema_length=None)
    n = len(rows[cols[0]])
    L = recs(rows[cols[0]], rows[cols[1]], 'a'); V = recs(rows[cols[2]], rows[cols[3]], 'b')
    P = pl.DataFrame({'s1_id': [f'a{i}' for i in range(n)], 'cand_id': [f'b{i}' for i in range(n)]})
    C = categorize(join_pairs(P, prep(L.lazy()).collect(), prep(V.lazy()).collect()), workers=1)
    return C.select('arel', 'nrel_tt', 'num_shift')


if __name__ == '__main__':
    inp, outp, src, tgt, W = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
    d = pl.read_parquet(inp)
    CH = 10000
    jobs = []
    for i in range(0, d.height, CH):
        c = d.slice(i, CH)
        jobs.append(({k: c[k].to_list() for k in ('n1', 'a1', 'n2', 'a2')}, ('n1', 'a1', 'n2', 'a2'), src))
        jobs.append(({k: c[k].to_list() for k in ('tn1', 'ta1', 'tn2', 'ta2')}, ('tn1', 'ta1', 'tn2', 'ta2'), tgt))
    res = []
    with mp.get_context('spawn').Pool(W) as pool:
        for k, r in enumerate(pool.imap(_cells, jobs)):
            res.append(r)
            if k % 20 == 0:
                print(f'[+{time.time() - T0:5.0f}s] chunk {k + 1}/{len(jobs)}', flush=True)
    S = pl.concat(res[0::2]); T = pl.concat(res[1::2])
    out = d.select('s1_id', 'cand_id', 'label').with_columns(
        S['arel'].alias('arel_s'), S['nrel_tt'].alias('tt_s'), S['num_shift'].alias('shift_s'),
        T['arel'].alias('arel_t'), T['nrel_tt'].alias('tt_t'), T['num_shift'].alias('shift_t'))
    out = out.with_columns(((pl.col('arel_s') == pl.col('arel_t')) & (pl.col('tt_s') == pl.col('tt_t'))).alias('cell_ok'),
                           ((pl.col('shift_s') == pl.col('shift_t')) | (pl.col('shift_s').is_null() & pl.col('shift_t').is_null())).alias('shift_ok'))
    out.write_parquet(outp)
    print('cell_ok', round(out['cell_ok'].mean(), 4), 'shift_ok', round(out['shift_ok'].mean(), 4),
          out.group_by('label').agg(pl.col('cell_ok').mean().round(4), pl.len()).sort('label').to_dicts(), f'{time.time() - T0:.0f}s', flush=True)
