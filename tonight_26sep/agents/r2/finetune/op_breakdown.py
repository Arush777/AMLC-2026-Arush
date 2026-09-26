"""India-rehearsal error breakdown by vendor-side operation for LOCO runs (read-only; judges_scratch harness + ops_flags).
usage: op_breakdown.py name=path/to/oof.parquet [...]   (India rows = fold -1)
Prints macro F0.5 (harness re-decode, must equal the run's headline), and per op: #true candidate pairs, FN rate, FP count."""
import sys, polars as pl, numpy as np
sys.path.insert(0, '/home/arush/amlc_ws/agents/ideas/judges_scratch')
import harness  # noqa: E402
ops = pl.read_parquet('/home/arush/amlc_ws/agents/ideas/judges_scratch/ops_flags.parquet').filter(pl.col('ctry') == 'india')
OPS = ['hon', 'legal_front', 'num_prefix', 'indic_name', 'indic_addr', 'a2e', 'domain', 'fka']
gt_all = pl.read_parquet(harness.GT).rename({'a': 's1_id', 'b': 'cand_id'})
rows = []
for arg in sys.argv[1:]:
    name, path = arg.split('=', 1)
    df = pl.read_parquet(path, columns=['s1_id', 'cand_id', 'label', 'cal', 'fold']).filter(pl.col('fold') == -1)
    s1 = df.select('s1_id').unique(); ntrue = gt_all.join(s1, on='s1_id', how='semi').group_by('s1_id').agg(pl.len().alias('n_true'))
    df = df.with_columns(pl.col('s1_id').cast(pl.Categorical).to_physical().alias('s1c'))
    out, sel, f = harness.evaluate(df, ntrue, 'cal', n_jobs=8, return_sel=True)
    d = df.select('s1_id', 'cand_id', 'label').with_columns(pl.Series('sel', sel)).join(ops.drop('sel', 'ce_logit', 'cal', 'ctry'), on=['s1_id', 'cand_id'], how='left')
    d = d.with_columns([pl.col(o).fill_null(False) for o in OPS])
    d = d.with_columns(pl.all_horizontal([~pl.col(o) for o in OPS]).alias('none'))
    r = {'run': name, **out}
    for o in OPS + ['none']:
        t = d.filter(pl.col(o))
        r[f'{o}_npos'] = int(t['label'].sum()); r[f'{o}_fnrate'] = round(float(((t['label'] == 1) & ~t['sel']).sum() / max(1, t['label'].sum())), 4)
        r[f'{o}_fp'] = int(((t['label'] == 0) & t['sel']).sum())
    r['FN_total'] = int(((d['label'] == 1) & ~d['sel']).sum()); r['FP_total'] = int(((d['label'] == 0) & d['sel']).sum())
    rows.append(r); print(r, flush=True)
t = pl.DataFrame(rows)
pl.Config.set_tbl_cols(60); pl.Config.set_tbl_width_chars(400)
print(t.select(['run', 'macro_f05', 'P', 'R', 'FN_total', 'FP_total'] + [f'{o}_fnrate' for o in OPS + ['none']]))
print(t.select(['run'] + [f'{o}_fp' for o in OPS + ['none']]))
