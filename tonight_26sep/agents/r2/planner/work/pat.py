"""Label-free pattern descriptors for France pairs (s1_id, cand_id)."""
import os
os.environ.setdefault('POLARS_MAX_THREADS', '8')
import polars as pl
S = '/home/arush/amlc_ws/agents/ideas/france_route_scratch'
DECOY = ['participations', 'holding', 'distribution', 'associes', 'international', 'snc']
DUAL = ['france', 'groupe', 'developpement']
def rec(t):
    d = pl.read_parquet(f'{S}/fr_{t}.parquet', columns=['entity_id', 'name_core', 'addr_street_number', 'addr_street', 'addr_city', 'raw_address'])
    return d.with_columns(pl.col('name_core').fill_null('').str.split(' ').list.eval(pl.element().filter(pl.element() != '')).alias('tok'),
                          pl.col('addr_street_number').str.extract(r'^(\d+)').cast(pl.Int64, strict=False).alias('num'),
                          (pl.col('raw_address').fill_null('').str.strip_chars() == '').alias('noaddr'))
_s1 = None; _ven = None
def tables():
    global _s1, _ven
    if _s1 is None:
        _s1 = rec('t1'); _ven = pl.concat([rec('t2'), rec('t3')])
        k = _s1.group_by('name_core').len().rename({'len': 'k_core'})
        _ven = _ven.join(k, on='name_core', how='left').with_columns(pl.col('k_core').fill_null(0))
    return _s1, _ven
def describe(pairs):
    s1, ven = tables()
    a = s1.select(pl.col('entity_id').alias('s1_id'), pl.col('name_core').alias('c1'), pl.col('tok').alias('t1'), pl.col('num').alias('n1'),
                  pl.col('addr_street').alias('st1'), pl.col('addr_city').alias('ci1'))
    b = ven.select(pl.col('entity_id').alias('cand_id'), pl.col('name_core').alias('c2'), pl.col('tok').alias('t2'), pl.col('num').alias('n2'),
                   pl.col('addr_street').alias('st2'), pl.col('addr_city').alias('ci2'), 'noaddr', 'k_core')
    d = pairs.join(a, on='s1_id', how='left').join(b, on='cand_id', how='left')
    d = d.with_columns(pl.col('t2').list.set_difference(pl.col('t1')).alias('add'), pl.col('t1').list.set_difference(pl.col('t2')).alias('drop'),
                       pl.col('t1').list.set_intersection(pl.col('t2')).list.len().alias('n_common'),
                       ((pl.col('st1') == pl.col('st2')) & (pl.col('ci1') == pl.col('ci2')) & (pl.col('st1') != '')).fill_null(False).alias('same_st'),
                       (pl.col('ci1') == pl.col('ci2')).fill_null(False).alias('same_city'),
                       (pl.col('n2') - pl.col('n1')).alias('delta'))
    d = d.with_columns((pl.col('same_st') & (pl.col('delta') == 0)).fill_null(False).alias('same_addr'),
                       (pl.col('c1') == pl.col('c2')).fill_null(False).alias('core_eq'),
                       pl.col('add').list.len().alias('n_add'), pl.col('drop').list.len().alias('n_drop'),
                       pl.col('add').list.eval(pl.element().is_in(DECOY)).list.any().fill_null(False).alias('add_decoy'),
                       pl.col('add').list.eval(pl.element().is_in(DUAL)).list.any().fill_null(False).alias('add_dual'))
    # coarse label-free cell
    name = (pl.when(pl.col('core_eq')).then(pl.lit('n_ident'))
            .when(pl.col('n_common') == 0).then(pl.lit('n_none'))
            .when((pl.col('n_drop') == 0) & (pl.col('n_add') > 0)).then(pl.lit('n_add'))
            .when((pl.col('n_add') == 0) & (pl.col('n_drop') > 0)).then(pl.lit('n_drop'))
            .when((pl.col('n_add') == 1) & (pl.col('n_drop') == 1)).then(pl.lit('n_swap1'))
            .otherwise(pl.lit('n_other')))
    addr = (pl.when(pl.col('noaddr')).then(pl.lit('a_empty'))
            .when(pl.col('same_addr')).then(pl.lit('a_same'))
            .when(pl.col('same_st') & pl.col('delta').is_not_null()).then(pl.lit('a_st_othernum'))
            .when(pl.col('same_st')).then(pl.lit('a_st_nonum'))
            .when(pl.col('same_city')).then(pl.lit('a_city'))
            .otherwise(pl.lit('a_diff')))
    return d.with_columns(name.alias('ncell'), addr.alias('acell'))
