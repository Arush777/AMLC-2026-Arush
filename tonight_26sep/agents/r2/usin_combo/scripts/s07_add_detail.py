import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from evalO2 import *
F6 = pl.col('sel_f6')
rows = []
for m in ('ce', 'llm'):
    p = pl.col(f'p_{m}'); un = pl.col('f6_owner').is_null()
    for t in (0.9, 0.95, 0.97, 0.98, 0.99, 0.995):
        rows.append(run(f'ADD_{m}_p>={t}_f6unassigned', F6, (p >= t) & un, vises=('vis',)))
R = show(rows)
# anatomy of the added pairs (CE p>=0.98, F6 unassigned): why did F6 reject?
A = T.filter(~F6 & (pl.col('p_ce') >= 0.98) & pl.col('f6_owner').is_null())
A = A.with_columns(pl.when(pl.col('p_f6').is_null() & pl.col('f6_top').is_null()).then(pl.lit('vendor_not_in_V_or_no_cands'))
                   .when(pl.col('p_f6').is_null()).then(pl.lit('s_not_in_F6_cands'))
                   .when(pl.col('f6_top') != pl.col('s1_id')).then(pl.lit('F6_top_is_other_S1'))
                   .when(pl.col('p_f6') < 0.5).then(pl.lit('F6_p<0.5'))
                   .when(pl.col('p_f6') - pl.col('p2') < 0.3).then(pl.lit('F6_margin<0.3'))
                   .otherwise(pl.lit('cap')).alias('why'))
print(A.group_by('why', 'country').agg(pl.len(), (pl.col('kind') == 'tp').sum().alias('tp'), (pl.col('kind') == 'xd').sum().alias('xd'),
      (pl.col('kind') == 'xo').sum().alias('xo'), pl.col('kind').is_in(['xm', 'xe']).sum().alias('invisible'),
      pl.col('p_f6').mean().alias('mean_p_f6')).sort('why', 'country'))
A.write_parquet(f'{W}/O_adds_ce098.parquet')
