"""Build France variants = F6_R14 (or F6_R134) + v2-only same-address 'filler' additions (+ optional 'developpement').
Writes full submission TSVs (US/IN rows = F6) under work/subs/ and prints expected dFrance under recipe-based P(true)."""
import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, numpy as np
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
from pat import describe
H = '/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'; os.makedirs(f'{W}/subs', exist_ok=True)
FR = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
FILL = ['et', 'fils', 'and', 'associes', 'cie', 'services']
DEV = ['developpement']
C = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet', columns=['s1_id', 'cand_id', 'cal', 'selected']).filter('selected')
D = describe(C)
only_in = lambda S: pl.col('add').list.eval(pl.element().is_in(S)).list.all() & (pl.col('n_add') >= 1)
D = D.with_columns((only_in(FILL) & (pl.col('acell') == 'a_same') & (pl.col('n_drop') <= 1)).alias('is_fill'),
                   (only_in(FILL + DEV) & pl.col('add').list.contains('developpement') & (pl.col('acell') == 'a_same') & (pl.col('n_drop') <= 1)).alias('is_dev'))
def f05(m, n, t):
    return np.where(t == 0, (n == 0).astype(float), np.where(m == 0, 0.0, 1.25 * m / np.maximum(n + 0.25 * t, 1e-9)))
def exp_delta(base, adds, rems, n_mc=200, seed=0):
    """Monte-Carlo expected per-S1 dF (sum over S1 = 'units'); base pairs assumed true; adds/rems carry column p."""
    rng = np.random.default_rng(seed)
    nb = base.group_by('s1_id').len().rename({'len': 'nb'})
    a = adds.group_by('s1_id').agg(pl.col('p').alias('pa')); r = rems.group_by('s1_id').agg(pl.col('p').alias('pr'))
    g = a.join(r, on='s1_id', how='full', coalesce=True).join(nb, on='s1_id', how='left').with_columns(pl.col('nb').fill_null(0))
    tot = np.zeros(n_mc)
    for s, pa, pr, n0 in g.iter_rows():
        pa = np.array(pa or [], float); pr = np.array(pr or [], float)
        ya = rng.random((n_mc, len(pa))) < pa; yr = rng.random((n_mc, len(pr))) < pr
        ta = ya.sum(1); tr = yr.sum(1); keep = n0 - len(pr)          # base pairs that stay (assumed true)
        t = keep + tr + ta
        before = f05(keep + tr, np.full(n_mc, n0), t)
        after = f05(keep + ta, np.full(n_mc, keep + len(pa)), t)
        tot += after - before
    return tot.mean(), tot.std()
def build(name, base_key, add_mask, p_of):
    base = pl.read_parquet(f'{W}/fr/{base_key}.parquet').join(FR, on='s1_id')
    taken = base.select('cand_id')
    add = D.filter(add_mask).join(base.select('s1_id', 'cand_id'), on=['s1_id', 'cand_id'], how='anti').join(taken, on='cand_id', how='anti')
    add = add.unique('cand_id', keep='first').select('s1_id', 'cand_id', 'is_fill', 'is_dev')
    new = pl.concat([base.select('s1_id', 'cand_id'), add.select('s1_id', 'cand_id')])
    new = new.with_columns(pl.int_range(pl.len()).over('s1_id').alias('_r')).filter(pl.col('_r') < 11).drop('_r')
    full = pl.read_parquet(f'{W}/fr/F6.parquet').join(FR, on='s1_id', how='anti')   # US/IN rows of F6
    allp = pl.concat([full.select('s1_id', 'cand_id'), new])
    agg = allp.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids'))
    ids = pl.read_csv(f'{H}/amlc-scored/submissions/matching_results_0.98725.tsv', separator='\t', quote_char=None, infer_schema=False).select('source1_entity_id')
    out = ids.join(agg, left_on='source1_entity_id', right_on='s1_id', how='left').with_columns(pl.col('matched_entity_ids').fill_null(''))
    assert out.height == 1_732_544
    out.write_csv(f'{W}/subs/matching_results_{name}.tsv', separator='\t', quote_style='never')
    e = [exp_delta(base, add.with_columns(pl.when(pl.col('is_dev')).then(pl.lit(pd)).otherwise(pl.lit(pf)).alias('p')), base.head(0).with_columns(pl.lit(0.0).alias('p')))[0] for pf, pd in p_of]
    print(f'{name}: base {base_key} {base.height:,} + adds {add.height:,} (fill {add["is_fill"].sum():,}, dev {add["is_dev"].sum():,}) -> France pairs {new.height:,} ({new.height/259452:.3f}/S1); '
          f'adds into base-empty S1: {add.join(base.select("s1_id").unique(), on="s1_id", how="anti").height:,}')
    for (pf, pd), v in zip(p_of, e):
        print(f'   P(true) fill={pf}, dev={pd}: expected dFrance {v/259452:+.5f} ({v:+.0f} units) -> dLB {0.1498*v/259452:+.6f}')
    return add
P = [(0.99, 0.84), (0.95, 0.70), (0.90, 0.50), (0.80, 0.30)]
if len(sys.argv) == 1:
  a1 = build('F6R14_fill', 'F6_R14', pl.col('is_fill'), P)
  a2 = build('F6R14_fill_dev', 'F6_R14', pl.col('is_fill') | pl.col('is_dev'), P)
  a3 = build('F6R134_fill_dev', 'F6_R134', pl.col('is_fill') | pl.col('is_dev'), P)
  a2.write_parquet(f'{W}/adds_fill_dev.parquet')
if len(sys.argv) > 1 and sys.argv[1] == 'r134fill':
    build('F6R134_fill', 'F6_R134', pl.col('is_fill'), P)
