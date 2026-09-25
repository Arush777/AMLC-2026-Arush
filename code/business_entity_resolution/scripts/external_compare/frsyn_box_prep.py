"""Box side of the French synthetic bench: full-schema norm tables for the two protocols and the France S1 list."""
import polars as pl, os
R='/data/amlc'; F=f'{R}/frsyn'
fr1=pl.read_parquet(f'{R}/norm/t1.parquet').filter(pl.col('country')=='france')
for proto in ('syn','mix'):
    D=f'{F}/U_{proto}/norm'; os.makedirs(D, exist_ok=True)
    fr1.write_parquet(f'{D}/t1.parquet')
    for s in ('2','3'):
        sy=pl.read_parquet(f'{F}/norm/sy{s}.parquet')
        if proto=='mix':
            real=pl.read_parquet(f'{R}/norm/t{s}.parquet').filter(pl.col('country')=='france')
            sy=pl.concat([real, sy.select(real.columns)], how='vertical_relaxed')
        sy.write_parquet(f'{D}/t{s}.parquet'); print(proto, 't'+s, sy.height)
p=pl.read_parquet(f'{R}/parquet/t1.parquet'); fl=p.join(fr1.select('entity_id'), on='entity_id', how='semi')
fl.write_parquet(f'{F}/fr_t1.parquet'); print('france S1 list', fl.height, fl.columns)
