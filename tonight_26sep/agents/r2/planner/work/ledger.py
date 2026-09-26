"""Label-free France ledger: recipe-class P(true) priors -> Monte-Carlo expected France F0.5 of every file.
Validation = must reproduce the one exact France label F6 - F3 = +0.00283 (+734 units) before ranking other files."""
import os, sys, itertools
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl, numpy as np
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'
FR = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
N = FR.height
files = {k: f'{W}/fr/{k}.parquet' for k in ['F6','F3','A1','A0','S0','C0','V0','F6_R14','F6_R134','oursV2_R14','v3blend_R14','v3blend_f6op_R14']}
for k in ['F6R14_fill','F6R134_fill','F6R14_fill_dev','F6R134_fill_dev']:
    files[k] = f'{W}/subs/matching_results_{k}.tsv'
def load(k, p):
    if p.endswith('.parquet'): return pl.read_parquet(p).join(FR, on='s1_id').select('s1_id','cand_id')
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema=False).rename({'source1_entity_id':'s1_id','matched_entity_ids':'m'}).join(FR, on='s1_id')
    return d.with_columns(pl.col('m').fill_null('').str.split(',')).explode('m').filter(pl.col('m') != '').rename({'m':'cand_id'})
S = {k: load(k, p) for k, p in files.items()}
S['v2'] = pl.read_parquet(f'{H}/fv2/runs/v2/fr_pred/pair_probs.parquet').filter('selected').select('s1_id','cand_id')
S['v3blend'] = pl.read_parquet(f'{H}/heur/sel_v3_blend.parquet').select('s1_id','cand_id')
S['v3f6op'] = pl.read_parquet(f'{H}/heur/sel_v3_blend_f6op.parquet').select('s1_id','cand_id')
Uu = pl.concat([d for d in S.values()]).unique()
rc = pl.read_parquet(f'{W}/recipe_classes.parquet').select('s1_id','cand_id','rc','acell','n_add','n_drop')
pat = pl.read_parquet(f'{W}/fr_union_pat.parquet').select('s1_id','cand_id','k_core')
Uu = Uu.join(rc, on=['s1_id','cand_id'], how='left').join(pat, on=['s1_id','cand_id'], how='left').with_columns(pl.col('rc').fill_null('z_other_name'), pl.col('acell').fill_null('a_diff'), pl.col('k_core').fill_null(1))
for k, d in S.items():
    Uu = Uu.join(d.with_columns(pl.lit(True).alias(k)).unique(['s1_id','cand_id']), on=['s1_id','cand_id'], how='left').with_columns(pl.col(k).fill_null(False))
Uu = Uu.join(FR.with_row_index('si'), on='s1_id')
si = Uu['si'].to_numpy().astype(np.int64)
M = {k: Uu[k].to_numpy() for k in S}
def priors(th):
    rcl, ac, kc = pl.col('rc'), pl.col('acell'), pl.col('k_core')
    e = (pl.when((rcl=='0_no_add') & (ac=='a_same')).then(0.99)
         .when((rcl=='0_no_add') & (ac=='a_empty')).then(pl.when(kc<=1).then(th['empty_unique']).otherwise(th['empty_pool']))
         .when((rcl=='0_no_add') & (ac=='a_st_othernum')).then(th['ident_othernum'])
         .when((rcl=='0_no_add') & (ac=='a_st_nonum')).then(0.8)
         .when(rcl=='0_no_add').then(th['ident_othercity'])
         .when((rcl=='1_filler') & (ac=='a_same')).then(th['filler_same'])
         .when((rcl=='1_filler') & (ac=='a_st_othernum')).then(0.8)
         .when(rcl=='1_filler').then(0.3)
         .when((rcl=='2_mixword') & (ac=='a_same')).then(th['mix_same'])
         .when((rcl=='2_mixword') & (ac=='a_st_othernum')).then(0.05)
         .when(rcl=='2_mixword').then(0.2)
         .when(rcl=='3_decoyword').then(0.02)
         .when((rcl=='4_otherword') & (ac=='a_same')).then(th['other_same'])
         .when(rcl=='4_otherword').then(0.3)
         .when((rcl=='z_other_name') & (ac=='a_same')).then(th['rename_same'])
         .when((rcl=='z_other_name') & (ac=='a_empty')).then(0.3)
         .otherwise(th['rename_other']))
    return Uu.select(e.alias('p'))['p'].to_numpy().astype(np.float64)
def evaluate(p, n_mc=24, lam_missing=0.10, seed=0):
    rng = np.random.default_rng(seed)
    n = {k: np.bincount(si, weights=M[k].astype(float), minlength=N) for k in S}
    out = {k: [] for k in S}
    for _ in range(n_mc):
        y = rng.random(len(p)) < p
        t = np.bincount(si, weights=y.astype(float), minlength=N) + rng.poisson(lam_missing, N)
        for k in S:
            m = np.bincount(si, weights=(y & M[k]).astype(float), minlength=N)
            f = np.where(t == 0, (n[k] == 0).astype(float), np.where(m == 0, 0.0, 1.25 * m / np.maximum(n[k] + 0.25 * t, 1e-9)))
            out[k].append(f.sum())
    return {k: np.array(v) for k, v in out.items()}
base = dict(empty_unique=0.95, empty_pool=0.5, ident_othernum=0.6, ident_othercity=0.3, filler_same=0.98, mix_same=0.85, other_same=0.6, rename_same=0.85, rename_other=0.2)
grid = dict(ident_othernum=[0.4, 0.8], other_same=[0.35, 0.85], rename_same=[0.65, 0.95], empty_pool=[0.35, 0.65], mix_same=[0.6, 0.9])
rows = []
def run(th, tag):
    p = priors(th); r = evaluate(p)
    f6 = r['F6']
    d = {k: (r[k] - f6).mean() for k in S}
    rows.append(dict(tag=tag, absF6=f6.mean()/N, **{k: d[k] for k in S}))
run(base, 'central')
for k, vals in grid.items():
    for v in vals:
        th = dict(base); th[k] = v; run(th, f'{k}={v}')
T = pl.DataFrame(rows)
pl.Config.set_tbl_cols(40); pl.Config.set_tbl_width_chars(400); pl.Config.set_tbl_rows(40)
show = ['tag','absF6','F3','v2','v3blend','v3f6op','oursV2_R14','v3blend_R14','v3blend_f6op_R14','F6_R14','F6_R134','F6R14_fill','F6R134_fill','F6R14_fill_dev','F6R134_fill_dev','A1','A0']
print('Expected France F0.5 difference vs F6, in UNITS (1 unit = 1/259,452 France). Anchor: F3 - F6 = -734 (exact, LB).')
print(T.select([pl.col('tag'), pl.col('absF6').round(4)] + [pl.col(c).round(0) for c in show[2:]]))
T.write_csv(f'{W}/ledger.csv')
