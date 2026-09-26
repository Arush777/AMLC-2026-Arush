"""Label-free pattern audit of a US/IN candidate file vs F6: classify the pairs it ADDS and REMOVES by address/name cell,
decoy-vocabulary words (train: group, holdings, enterprises, ... P(true)=0 at any address), prefix signature, and 1/k pool.
Usage: usin_audit.py FILE.tsv [REF.tsv]"""
import os, sys
os.environ['POLARS_MAX_THREADS'] = '8'
import polars as pl
pl.Config.set_tbl_cols(16); pl.Config.set_tbl_width_chars(230); pl.Config.set_tbl_rows(60)
H='/home/arush/amlc_ws'; W=f'{H}/agents/r2/planner/work'
sys.path.insert(0, W)
from load_fr import load
f = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else f'{H}/amlc-scored/submissions/matching_results_0.98725.tsv'
FR = pl.read_parquet(f'{H}/f2/data/t1_france.parquet').select(pl.col('entity_id').alias('s1_id'))
def pairs(p):
    d = load(p).join(FR, on='s1_id', how='anti')
    return d.with_columns(pl.col('m').fill_null('').str.split(',')).explode('m').filter(pl.col('m')!='').rename({'m':'cand_id'}).select('s1_id','cand_id')
X = pairs(f); R = pairs(ref)
add = X.join(R, on=['s1_id','cand_id'], how='anti').with_columns(pl.lit('added').alias('chg'))
rem = R.join(X, on=['s1_id','cand_id'], how='anti').with_columns(pl.lit('removed').alias('chg'))
ch = pl.concat([add, rem])
print(f'{os.path.basename(f)} vs {os.path.basename(ref)}: US/IN pairs {X.height:,} vs {R.height:,}; added {add.height:,}, removed {rem.height:,}; S1 touched {ch["s1_id"].n_unique():,}')
cols = ['entity_id','country','raw_name','raw_address','name_core','addr_street','addr_street_number','addr_city']
t1 = pl.read_parquet(f'{H}/blocks/norm/t1.parquet', columns=cols).filter(pl.col('country')!='france')
kc = t1.group_by('country','name_core').len().rename({'len':'k_core'})
tv = pl.concat([pl.read_parquet(f'{H}/blocks/norm/{t}.parquet', columns=cols) for t in ('t2','t3')]).filter(pl.col('country')!='france')
tv = tv.join(kc, on=['country','name_core'], how='left').with_columns(pl.col('k_core').fill_null(0))
a = t1.rename({c: c+'_1' for c in cols if c!='entity_id'}).rename({'entity_id':'s1_id'})
b = tv.rename({c: c+'_2' for c in cols if c!='entity_id'}).rename({'entity_id':'cand_id'})
d = ch.join(a, on='s1_id', how='left').join(b, on='cand_id', how='left')
tok = lambda c: pl.col(c).fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element()!=''))
d = d.with_columns(tok('name_core_1').alias('t1'), tok('name_core_2').alias('t2'))
d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'), pl.col('t1').list.set_intersection(pl.col('t2')).list.len().alias('nc'),
                   (pl.col('raw_address_2').fill_null('').str.strip_chars()=='').alias('noaddr'),
                   ((pl.col('addr_street_1')==pl.col('addr_street_2')) & (pl.col('addr_city_1')==pl.col('addr_city_2')) & (pl.col('addr_street_1')!='')).fill_null(False).alias('same_st'),
                   (pl.col('addr_street_number_1')==pl.col('addr_street_number_2')).fill_null(False).alias('same_num'))
DEC = ['group','holdings','enterprises','industries','ventures','overseas','exports','trading','solutions','technologies','international','india','infratech']
d = d.with_columns(
    pl.when(pl.col('noaddr')).then(pl.lit('a_empty')).when(pl.col('same_st') & pl.col('same_num')).then(pl.lit('a_same')).when(pl.col('same_st')).then(pl.lit('a_shift')).otherwise(pl.lit('a_other')).alias('acell'),
    pl.when(pl.col('name_core_1')==pl.col('name_core_2')).then(pl.lit('n_ident')).when(pl.col('nc')==0).then(pl.lit('n_rename')).when(pl.col('add').list.len()==0).then(pl.lit('n_drop'))
      .when(pl.col('drop').list.len()==0).then(pl.lit('n_add')).otherwise(pl.lit('n_swap')).alias('ncell'),
    pl.col('add').list.eval(pl.element().is_in(DEC)).list.any().fill_null(False).alias('decoy_word'),
    (pl.col('t2').list.first()==pl.col('add').list.first()).fill_null(False).alias('prefix'),
    ((pl.col('k_core')>=2) & pl.col('noaddr') & (pl.col('name_core_1')==pl.col('name_core_2'))).alias('pool'))
print(d.group_by('chg','country_1').agg(pl.len(), pl.col('decoy_word').mean().round(3), pl.col('prefix').mean().round(3), pl.col('pool').mean().round(3), (pl.col('acell')=='a_empty').mean().round(3).alias('empty'), (pl.col('acell')=='a_shift').mean().round(3).alias('shift')).sort('chg','country_1'))
print(d.group_by('chg','acell','ncell').len().pivot(on='chg', index=['acell','ncell'], values='len').fill_null(0).sort('acell','ncell'))
flag = d.filter(pl.col('chg')=='added').filter(pl.col('decoy_word') | ((pl.col('acell')=='a_shift') & (pl.col('add').list.len()>0)) | ((pl.col('acell')=='a_empty') & (pl.col('add').list.len()>0)))
print(f'RED-FLAG adds (decoy word, or added word with shifted number or empty address): {flag.height:,} of {add.height:,}')
cc = X.with_columns(pl.col('cand_id').str.slice(0,2).alias('src')).group_by('s1_id','src').len()
viol = cc.filter(((pl.col('src')=='S2') & (pl.col('len')>5)) | ((pl.col('src')=='S3') & (pl.col('len')>6)))
print(f'generator-cap violations (train truth max 5 S2 / 6 S3 per S1): {viol.height} S1-source groups')
