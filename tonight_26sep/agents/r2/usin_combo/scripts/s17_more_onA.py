import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
import onA as E
from onA import *
A = pl.col('sA'); un = pl.col('ownA').is_null(); ne = pl.col('s1_id').is_in(A_S1)
m = 'lallfr'; p = pl.col(f'p_{m}')
ADD = (p >= 0.98) & un & ne
BASE2 = F(A | ADD)
print('=== candidates beyond ADD(0.98): A-unassigned, L2 p in [0.5, 0.98), by pA band (A decision score; null = pair not in A universe)')
X = T.filter(~A & un & ne & (p >= 0.5) & (p < 0.98)).with_columns(
    pl.col('pA').fill_null(-1).cut([-0.5, 0.01, 0.1, 0.3, 0.5, 0.65, 1.01]).alias('pA_band'), p.cut([0.8, 0.9, 0.95]).alias('p_band'))
print(X.group_by('p_band', 'pA_band').agg(pl.len(), (pl.col('kind') == 'tp').sum().alias('tp'), pl.col('kind').is_in(['xd', 'xo']).sum().alias('visFP'),
      (pl.col('kind') == 'inv').sum().alias('inv')).sort('p_band', 'pA_band'))
print('=== 2D rules on top of A + ADD(0.98)')
for t1 in (0.8, 0.9, 0.95):
    for t2 in (0.05, 0.1, 0.3):
        rule(f'+ADD2 L2 p>={t1} & pA>={t2} (unassigned, nonempty)', A | ADD | ((p >= t1) & (pl.col('pA').fill_null(0) >= t2) & un & ne), base=BASE2)
print('=== source-split prior: lower threshold for candidates of the source missing from A\'s set (other source present)')
cnt = T.filter(A).group_by('s1_id').agg((pl.col('vsrc') == 'S2').sum().alias('a2'), (pl.col('vsrc') == 'S3').sum().alias('a3'))
T2 = T.join(cnt, on='s1_id', how='left').with_columns(pl.col('a2').fill_null(0), pl.col('a3').fill_null(0))
E.T = T2
miss1 = ((pl.col('vsrc') == 'S2') & (pl.col('a2') == 0) & (pl.col('a3') >= 1)) | ((pl.col('vsrc') == 'S3') & (pl.col('a3') == 0) & (pl.col('a2') >= 1))
miss2 = ((pl.col('vsrc') == 'S2') & (pl.col('a2') == 0) & (pl.col('a3') >= 2)) | ((pl.col('vsrc') == 'S3') & (pl.col('a3') == 0) & (pl.col('a2') >= 2))
for nm, cond in (('missing-source (other>=1)', miss1), ('missing-source (other>=2)', miss2)):
    for t in (0.5, 0.7, 0.8, 0.9, 0.95):
        rule(f'+ADD L2 p>={t} if {nm}', A | ADD | ((p >= t) & un & ne & cond), base=BASE2)
print('=== SWAP: A assigned v to s2 != s; L2 p(s,v) >= t and L2 p(s2,v) < 0.1 or missing (effect on s2 counted if s2 in O)')
Tall = E.T
own = Tall.filter(pl.col('ownA').is_not_null() & (pl.col('ownA') != pl.col('s1_id')) & (p >= 0.98)).select('s1_id', 'cand_id', 'ownA', 'kind', p.alias('pl2'))
own = own.join(Tall.select(pl.col('s1_id').alias('ownA'), 'cand_id', p.alias('p_own')), on=['ownA', 'cand_id'], how='left')
print(own.group_by('kind', pl.col('p_own').is_null().alias('own_pair_unscored'), (pl.col('p_own').fill_null(0) < 0.1).alias('own_low')).len())
E.T = Tall
