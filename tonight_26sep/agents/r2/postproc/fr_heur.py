"""France heuristic layer (label-free rules from the ideation agents) applied to any France decision set.
Usage: fr_heur.py NAME=pairs.parquet(s1_id,cand_id[,cal]) ...   (selected pairs of each base system)
Writes heur/out/<NAME>_changes.parquet and prints per-rule counts + expected France dF0.5 (per-S1 exact, p per rule)."""
import os, sys, re, polars as pl, numpy as np
H = os.path.expanduser('~/amlc_ws'); S = f'{H}/agents/ideas/france_route_scratch'
pl.Config.set_tbl_rows(60); pl.Config.set_tbl_width_chars(220)
DECOY = {'international', 'participations', 'holding', 'distribution', 'snc'}
DUAL = {'france', 'groupe', 'developpement'}
NOISE = {'services', 'cie', 'associes', 'fils', 'ei', 'et', 'society', 'trust', 'foundation', 'board', 'authority', 'commission', 'association', 'the'}
SHIFT = {1, 2, 3, 4, 5, 7, 9, 11, 13, 21}
# p(true) per rule: (low, central, high) from the agents' label-free estimates (see rules table in the report)
P = {'R1_decoyword_shift': (0.0, 0.01, 0.03), 'R2_identical_shift': (0.0, 0.03, 0.08), 'R3_samaddr_catswap': (0.05, 0.12, 0.20),
     'R4_unique_emptyaddr': (0.90, 0.95, 0.97), 'R5_samaddr_noiseadd': (0.85, 0.90, 0.95)}

def rec(t):
    d = pl.read_parquet(f'{S}/fr_{t}.parquet', columns=['entity_id', 'name_core', 'addr_street_number', 'addr_street', 'addr_city', 'raw_address'])
    return d.with_columns(pl.col('name_core').fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element() != '')).alias('tok'),
                          pl.col('addr_street_number').str.extract(r'^(\d+)$').cast(pl.Int64).alias('num'),
                          (pl.col('raw_address').fill_null('').str.strip_chars() == '').alias('noaddr'))
s1 = rec('t1'); ven = pl.concat([rec('t2'), rec('t3')])
from rapidfuzz import fuzz
# category vocabulary (label-free): tokens in >= 300 France S1 name cores, minus noise / decoy / dual words
CAT = set(s1.select(pl.col('tok').explode().alias('w')).group_by('w').len().filter(pl.col('len') >= 300)['w'].to_list()) - NOISE - DECOY - DUAL

def describe(pairs):
    a = s1.select(pl.col('entity_id').alias('s1_id'), pl.col('name_core').alias('c1'), pl.col('tok').alias('t1'), pl.col('num').alias('n1'),
                  pl.col('addr_street').alias('st1'), pl.col('addr_city').alias('ci1'))
    b = ven.select(pl.col('entity_id').alias('cand_id'), pl.col('name_core').alias('c2'), pl.col('tok').alias('t2'), pl.col('num').alias('n2'),
                   pl.col('addr_street').alias('st2'), pl.col('addr_city').alias('ci2'), 'noaddr')
    d = pairs.join(a, on='s1_id', how='left').join(b, on='cand_id', how='left')
    d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'),
                       ((pl.col('st1') == pl.col('st2')) & (pl.col('ci1') == pl.col('ci2'))).fill_null(False).alias('same_st'),
                       (pl.col('n2') - pl.col('n1')).alias('delta'))
    return d.with_columns((pl.col('same_st') & (pl.col('delta') == 0)).fill_null(False).alias('same_addr'))

def flags(d):
    pure_add = (pl.col('drop').list.len() == 0) & (pl.col('add').list.len() > 0)
    return d.with_columns(
        (pure_add & pl.col('add').list.eval(pl.element().is_in(list(DECOY | DUAL))).list.all() & pl.col('same_st') & pl.col('delta').is_between(1, 21)).fill_null(False).alias('R1_decoyword_shift'),
        ((pl.col('c1') == pl.col('c2')) & pl.col('same_st') & pl.col('delta').is_in(list(SHIFT))).fill_null(False).alias('R2_identical_shift'),
        (pl.col('same_addr') & (pl.col('add').list.len() == 1) & (pl.col('drop').list.len() == 1)
         & pl.col('add').list.first().is_in(list(CAT)) & pl.col('drop').list.first().is_in(list(CAT))
         & (pl.struct(a=pl.col('add').list.first(), b=pl.col('drop').list.first()).map_elements(lambda r: fuzz.ratio(r['a'] or '', r['b'] or ''), return_dtype=pl.Float64) < 60)).fill_null(False).alias('R3_samaddr_catswap'),
        (pure_add & pl.col('add').list.eval(pl.element().is_in(list(NOISE))).list.all() & pl.col('same_addr')).fill_null(False).alias('R5_samaddr_noiseadd'))

# R4 candidates: vendor with no address whose name_core equals exactly one France S1's name_core
u = s1.group_by('name_core').agg(pl.col('entity_id').first().alias('s1_id'), pl.len().alias('k')).filter((pl.col('k') == 1) & (pl.col('name_core') != ''))
R4 = ven.filter(pl.col('noaddr')).join(u, on='name_core').select('s1_id', pl.col('entity_id').alias('cand_id'))
# R5 candidates come from the France candidate table (pairs the pipeline could have selected)
C = pl.scan_parquet(f'{H}/f2/f3/cands_fr_test_mx_ce_llm.parquet').select('s1_id', 'cand_id').collect()
R5c = flags(describe(C)).filter('R5_samaddr_noiseadd').select('s1_id', 'cand_id')
print(f'recall pools: R4 unique-name no-address pairs {R4.height:,}; R5 same-address noise-word additions in candidates {R5c.height:,}', flush=True)

def f05(tp, npred, ntrue):
    if ntrue == 0: return 1.0 if npred == 0 else 0.0
    if tp == 0: return 0.0
    p, r = tp / npred, tp / ntrue
    return 1.25 * p * r / (0.25 * p + r)

def expected_delta(sel, removed, added, pk):
    """per-S1 expected F0.5 change: unchanged selected pairs assumed true, each changed pair true w.p. its rule's p."""
    rm = removed.group_by('s1_id').agg(pl.col('p').alias('pr')); ad = added.group_by('s1_id').agg(pl.col('p').alias('pa'))
    n = sel.group_by('s1_id').len().rename({'len': 'n'})
    g = rm.join(ad, on='s1_id', how='full', coalesce=True).join(n, on='s1_id', how='left').with_columns(pl.col('n').fill_null(0))
    tot = 0.0; rng = np.random.default_rng(0)
    for s, pr, pa, nn in g.iter_rows():
        pr = pr or []; pa = pa or []; base_tp = nn - len(pr)
        if len(pr) + len(pa) <= 12:  # exact enumeration over truth of changed pairs
            k = len(pr) + len(pa); ps = list(pr) + list(pa); ev = 0.0
            for m in range(1 << k):
                w = 1.0; tr_r = tr_a = 0
                for j in range(k):
                    bit = (m >> j) & 1; w *= ps[j] if bit else 1 - ps[j]
                    if bit and j < len(pr): tr_r += 1
                    if bit and j >= len(pr): tr_a += 1
                ntrue = base_tp + tr_r + tr_a
                before = f05(base_tp + tr_r, nn, ntrue); after = f05(base_tp + tr_a, nn - len(pr) + len(pa), ntrue)
                ev += w * (after - before)
            tot += ev
    return tot / 259452

def run(name, sel):
    sel = sel.select('s1_id', 'cand_id').unique()
    d = flags(describe(sel)); out = []
    rem = pl.concat([d.filter(r).select('s1_id', 'cand_id', pl.lit(r).alias('rule')) for r in ['R1_decoyword_shift', 'R2_identical_shift', 'R3_samaddr_catswap']])
    rem = rem.unique(['s1_id', 'cand_id'], keep='first')
    taken = set(sel['cand_id'].to_list())
    add4 = R4.join(sel, on=['s1_id', 'cand_id'], how='anti').filter(~pl.col('cand_id').is_in(list(taken))).with_columns(pl.lit('R4_unique_emptyaddr').alias('rule'))
    add5 = R5c.join(sel, on=['s1_id', 'cand_id'], how='anti').filter(~pl.col('cand_id').is_in(list(taken))).with_columns(pl.lit('R5_samaddr_noiseadd').alias('rule'))
    add = pl.concat([add4, add5]).unique('cand_id', keep='first')
    print(f'\n== {name}: {sel.height:,} selected France pairs ({sel.height / 259452:.3f}/S1)')
    rows = []
    for r in P:
        rr = rem.filter(pl.col('rule') == r) if r.startswith(('R1', 'R2', 'R3')) else add.filter(pl.col('rule') == r)
        ests = []
        for i in range(3):
            x = rr.with_columns(pl.lit(P[r][i]).alias('p'))
            ests.append(expected_delta(sel, x if r.startswith(('R1', 'R2', 'R3')) else x.head(0), x if r.startswith('R4') or r.startswith('R5') else x.head(0), None))
        rows.append((r, rr.height, *ests))
        print(f'  {r:22s} {"remove" if r[:2] in ("R1","R2","R3") else "add   "} {rr.height:7,d} pairs   exp dFrance {ests[1]:+.5f} (range {min(ests):+.5f} .. {max(ests):+.5f})  -> dLB {0.1498*ests[1]:+.6f}')
    os.makedirs(f'{H}/agents/r2/postproc/out', exist_ok=True)
    pl.concat([rem.with_columns(pl.lit('remove').alias('act')), add.with_columns(pl.lit('add').alias('act'))]).write_parquet(f'{H}/agents/r2/postproc/out/{name}_changes.parquet')
    return rows

if __name__ == '__main__':
    for arg in sys.argv[1:]:
        name, path = arg.split('=', 1)
        sel = pl.read_parquet(path)
        if 'selected' in sel.columns: sel = sel.filter('selected')
        run(name, sel)
