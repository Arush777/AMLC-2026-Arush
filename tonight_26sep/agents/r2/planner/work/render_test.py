"""Rendering-signature test: do decoy vendors copy the S1's raw address/name formatting more (or less) than true vendors?
Train (labels): same-address single-word additions, true vs decoy. France: compare word groups."""
import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
pl.Config.set_tbl_cols(16); pl.Config.set_tbl_width_chars(240); pl.Config.set_tbl_rows(60)
H='/home/arush/amlc_ws'
def feats(d, n1="raw_name_1", n2="raw_name_2", a1="raw_address_1", a2="raw_address_2"):
    return d.with_columns(
        (pl.col(a1) == pl.col(a2)).alias('addr_exact'),
        (pl.col(a1).str.to_lowercase() == pl.col(a2).str.to_lowercase()).alias('addr_ci'),
        (pl.col(n2) == pl.col(n2).str.to_uppercase()).alias('v_upper'),
        (pl.col(n1).str.split(' ').list.first() == pl.col(n2).str.split(' ').list.first()).alias('first_tok_same_case'),
        (pl.col(a2).str.split(',').list.len() == pl.col(a1).str.split(',').list.len()).alias('same_nparts'),
        (pl.col(n2) == pl.col(n2).str.to_lowercase()).alias('v_lower'),
        (pl.col(n1) == pl.col(n1).str.to_lowercase()).alias('s_lower'),
        pl.col('add').list.first().is_not_null().alias('_h'),
        (pl.col('t2').list.first() == pl.col('add').list.first()).fill_null(False).alias('add_is_prefix'),
        (pl.col('t2').list.last() == pl.col('add').list.last()).fill_null(False).alias('add_is_suffix'))
# ---- train
o = pl.read_parquet(f'{H}/fv2/runs/v2/oof.parquet', columns=['s1_id','cand_id','label'])
cols = ['entity_id','raw_name','raw_address','name_core','addr_street','addr_street_number','addr_city']
s1 = pl.read_parquet(f'{H}/blocks/norm/s1.parquet', columns=cols+['country']).rename({c: c+'_1' for c in cols[1:]}).rename({'entity_id':'s1_id'})
ven = pl.concat([pl.read_parquet(f'{H}/blocks/norm/{t}.parquet', columns=cols) for t in ('s2','s3')]).rename({c: c+'_2' for c in cols[1:]}).rename({'entity_id':'cand_id'})
d = o.join(s1, on='s1_id').join(ven, on='cand_id')
d = d.filter((pl.col('addr_street_1')==pl.col('addr_street_2')) & (pl.col('addr_city_1')==pl.col('addr_city_2')) & (pl.col('addr_street_number_1')==pl.col('addr_street_number_2')) & (pl.col('addr_street_1')!=''))
tok = lambda c: pl.col(c).fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element()!=''))
d = d.with_columns(tok('name_core_1').alias('t1'), tok('name_core_2').alias('t2'))
d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'), pl.col('t1').list.set_intersection(pl.col('t2')).list.len().alias('nc'))
x = feats(d.filter((pl.col('add').list.len()==1) & (pl.col('drop').list.len()<=1) & (pl.col('nc')>=1)))
print('TRAIN same-address single-word additions: rendering stats by label')
print(x.group_by('country','label').agg(pl.len(), *[pl.col(c).mean().round(3) for c in ['v_lower','s_lower','v_upper','first_tok_same_case','add_is_prefix','add_is_suffix']]).sort('country','label'))
# ---- France
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/planner/work')
rc = pl.read_parquet(f'{H}/agents/r2/planner/work/recipe_classes.parquet').filter(pl.col('acell')=='a_same')
S = f'{H}/agents/ideas/france_route_scratch'
t1 = pl.read_parquet(f'{S}/fr_t1.parquet', columns=['entity_id','raw_name','raw_address','name_core']).rename({'entity_id':'s1_id','raw_name':'raw_name_1','raw_address':'raw_address_1','name_core':'c1'})
tv = pl.concat([pl.read_parquet(f'{S}/fr_{t}.parquet', columns=['entity_id','raw_name','raw_address','name_core']) for t in ('t2','t3')]).rename({'entity_id':'cand_id','raw_name':'raw_name_2','raw_address':'raw_address_2','name_core':'c2'})
f = rc.join(t1, on='s1_id').join(tv, on='cand_id')
f = f.with_columns(tok('c1').alias('t1'), tok('c2').alias('t2'))
f = f.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'))
grp = (pl.when(pl.col('add').list.eval(pl.element().is_in(['participations','holding','distribution','international'])).list.any()).then(pl.lit('pure_decoy_word'))
       .when(pl.col('add').list.contains('france')).then(pl.lit('france'))
       .when(pl.col('add').list.contains('groupe')).then(pl.lit('groupe'))
       .when(pl.col('add').list.contains('developpement')).then(pl.lit('developpement'))
       .when(pl.col('add').list.eval(pl.element().is_in(['et','fils','and','associes','cie','services'])).list.all() & (pl.col('add').list.len()>0)).then(pl.lit('filler'))
       .when(pl.col('add').list.len()==0).then(pl.lit('no_add'))
       .otherwise(pl.lit('other_word')))
f = feats(f.with_columns(grp.alias('g')))
f = f.with_columns(pl.when(pl.col('F6') & pl.col('v2')).then(pl.lit('both')).when(pl.col('F6')).then(pl.lit('F6only')).when(pl.col('v2')).then(pl.lit('v2only')).otherwise(pl.lit('neither')).alias('who'))
print(f.group_by('g','who').agg(pl.len(), *[pl.col(c).mean().round(4) for c in ['v_lower','add_is_prefix','first_tok_same_case']]).sort('g','who'))
print('\nFRANCE same-address candidates: rendering stats by added-word group (selection shares of F6 / v2 shown)')
print(f.group_by('g').agg(pl.len(), *[pl.col(c).mean().round(3) for c in ['v_lower','s_lower','v_upper','first_tok_same_case','add_is_prefix','add_is_suffix']], pl.col('F6').mean().round(3).alias('F6sel'), pl.col('v2').mean().round(3).alias('v2sel')).sort('g'))
