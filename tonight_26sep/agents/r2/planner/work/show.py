import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
pl.Config.set_tbl_cols(12); pl.Config.set_tbl_width_chars(260); pl.Config.set_tbl_rows(60); pl.Config.set_fmt_str_lengths(70)
H='/home/arush/amlc_ws'; W = f'{H}/agents/r2/planner/work'; S = f'{H}/agents/ideas/france_route_scratch'
U = pl.read_parquet(f'{W}/fr_union.parquet').join(pl.read_parquet(f'{W}/fr_union_pat.parquet'), on=['s1_id','cand_id'])
t1 = pl.read_parquet(f'{S}/fr_t1.parquet', columns=['entity_id','raw_name','raw_address']).rename({'entity_id':'s1_id','raw_name':'s1_name','raw_address':'s1_addr'})
tv = pl.concat([pl.read_parquet(f'{S}/fr_{t}.parquet', columns=['entity_id','raw_name','raw_address']) for t in ('t2','t3')]).rename({'entity_id':'cand_id','raw_name':'v_name','raw_address':'v_addr'})
def show(expr, n=25, seed=0, title=''):
    d = U.filter(expr)
    print(f'\n### {title}: {d.height} pairs')
    d = d.sample(min(n, d.height), seed=seed).join(t1, on='s1_id').join(tv, on='cand_id')
    print(d.select('s1_name','v_name','s1_addr','v_addr', pl.col('p_v2').round(3), pl.col('lg_q35').round(1)))
which = sys.argv[1]
if which == 'v2clean':
    show(pl.col('v2') & ~pl.col('F6') & ~pl.col('add_decoy') & ~pl.col('add_dual') & pl.col('acell').is_in(['a_same']) & pl.col('ncell').is_in(['n_other']), title='v2-only, n_other a_same clean')
    show(pl.col('v2') & ~pl.col('F6') & ~pl.col('add_decoy') & ~pl.col('add_dual') & pl.col('acell').is_in(['a_same']) & pl.col('ncell').is_in(['n_swap1']), title='v2-only, n_swap1 a_same clean')
if which == 'v2dirty':
    show(pl.col('v2') & ~pl.col('F6') & pl.col('add_decoy') & pl.col('acell').is_in(['a_same']), title='v2-only, decoy word, a_same')
    show(pl.col('v2') & ~pl.col('F6') & pl.col('add_dual') & pl.col('acell').is_in(['a_same']), title='v2-only, dual word, a_same')
    show(pl.col('v2') & ~pl.col('F6') & pl.col('ncell').is_in(['n_ident']) & pl.col('acell').is_in(['a_st_othernum']), title='v2-only, identical name, other number')
if which == 'f6only':
    show(pl.col('F6') & ~pl.col('in_w50') & (pl.col('ncell')=='n_none') & (pl.col('acell')=='a_same'), title='F6-only outside w50, rename same addr')
    show(pl.col('F6') & ~pl.col('v2') & pl.col('in_w50') & (pl.col('ncell')=='n_swap1') & (pl.col('acell')=='a_same'), title='F6-only in w50, swap1 same addr')
    show(pl.col('F6') & ~pl.col('v2') & pl.col('in_w50') & (pl.col('ncell')=='n_none') & (pl.col('acell')=='a_same'), title='F6-only in w50, rename same addr')
