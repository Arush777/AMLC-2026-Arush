import sys
sys.path.insert(0, '/home/arush/amlc_ws/agents/r2/usin_combo/scripts')
from evalO import *
pl.Config.set_tbl_rows(200); pl.Config.set_tbl_width_chars(250)
# head-to-head: F6 vs ours (CE / LLM) on O
R = compare(T, ['sel_ce', 'sel_llm'])
print(R.with_columns(pl.col(pl.Float64).round(5)))
# actual full-universe OOF F on O for ours (all FPs, no restriction) to validate the weighting
for col in ('sel_ce', 'sel_llm'):
    P = per_s1(T, col)
    f = f05(P['tp'], P['xd'] + P['xo'] + P['xu'], P['n'])
    print(col, 'full-universe OOF F on O:', {c: round(float(f[(P['country'] == c).to_numpy()].mean()), 5) for c in ('US', 'India')})
P = per_s1(T, 'sel_f6')
print('F6 visible FP: xd', P['xd'].sum(), 'xo', P['xo'].sum(), '| tp', P['tp'].sum(), 'n', P['n'].sum())
for col in ('sel_ce', 'sel_llm'):
    P = per_s1(T, col); print(col, 'xd', P['xd'].sum(), 'xo', P['xo'].sum(), 'xu', P['xu'].sum(), 'tp', P['tp'].sum())
