import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from evalO import *
pl.Config.set_tbl_rows(200); pl.Config.set_tbl_width_chars(250)
for m in ('ce', 'llm'):
    p = f'p_{m}'; s = f'sel_{m}'
    print(f'==== model {m}: disagreement classes on O (pairs)')
    X = T.with_columns(pl.when(pl.col('sel_f6') & pl.col(s)).then(pl.lit('both')).when(pl.col('sel_f6')).then(pl.lit('f6_only'))
                       .when(pl.col(s)).then(pl.lit('ours_only')).otherwise(pl.lit('neither')).alias('cls'))
    print(X.group_by('cls', 'country').agg(pl.len(), (pl.col('kind') == 'tp').sum().alias('tp'), (pl.col('kind') == 'xd').sum().alias('xd'),
          (pl.col('kind') == 'xo').sum().alias('xo'), (pl.col('kind') == 'unobs').sum().alias('xu')).sort('cls', 'country'))
    # F6-only by our p band
    bands = [-1, 0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.01]
    Y = X.filter(pl.col('cls') == 'f6_only').with_columns(pl.col(p).fill_null(-0.5).cut(bands).alias('band'))
    print('F6-only pairs by our p band (null p = not in our candidates -> band (-1,0.001] with p=-0.5)')
    print(Y.group_by('band').agg(pl.len(), (pl.col('kind') == 'tp').mean().alias('tp_rate'), (pl.col('kind') == 'xd').sum().alias('xd'),
                                 (pl.col('kind') == 'xo').sum().alias('xo'), pl.col(p).is_null().sum().alias('not_in_ours')).sort('band'))
    print('ours-only pairs by our p band / F6 status')
    Z = X.filter(pl.col('cls') == 'ours_only').with_columns(pl.col(p).cut(bands).alias('band'),
        pl.when(pl.col('f6_owner').is_not_null()).then(pl.lit('f6_assigned_elsewhere')).when(pl.col('p_f6').is_null()).then(pl.lit('not_in_f6_cands'))
        .otherwise(pl.lit('f6_rejected')).alias('f6st'))
    print(Z.group_by('band', 'f6st').agg(pl.len(), (pl.col('kind') == 'tp').mean().alias('tp_rate'), (pl.col('kind') == 'xd').sum().alias('xd'),
                                         (pl.col('kind') == 'xo').sum().alias('xo'), (pl.col('kind') == 'unobs').sum().alias('xu')).sort('band', 'f6st'))
    # true pairs missed by both
    print('true pairs missed by both:', X.filter((pl.col('cls') == 'neither') & (pl.col('kind') == 'tp')).height,
          ' of which not in our cands', X.filter((pl.col('cls') == 'neither') & (pl.col('kind') == 'tp') & pl.col(p).is_null()).height,
          ' not in F6 cands', X.filter((pl.col('cls') == 'neither') & (pl.col('kind') == 'tp') & pl.col('p_f6').is_null()).height)
