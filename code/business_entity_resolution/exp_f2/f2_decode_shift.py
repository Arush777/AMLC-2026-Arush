"""exp26/f2: label-free count-matched France decode (second candidate).
Target = the SAME model's predicted-empty share on its US/IN held-out OOF (oof.parquet of the training run, all evaluated
S1, decoded exactly like src.predict: expected-F0.5, min_prob 0, max_k None, then the one-parent rule; no labels used).
France: one logit shift s on the calibrated France probabilities (p = sigmoid(logit(cal) + s)), decoded the same way;
s chosen by bisection so that the France predicted-empty share equals the target. s = 0 must reproduce src.predict's
`selected` column exactly (checked). Writes OUT_DIR/matching_results.tsv (France S1 in t1 order) + shift.json, and prints
per-file count statistics (empty share, matches/S1, S2 share of matches, P(no S2), P(no S3), mean S2/S3 per S1) for the
OOF decode, France default (s = 0) and France count-matched.
Usage: f2_decode_shift.py FR_PAIR_PROBS RUN_DIR OUT_DIR"""
import os, sys, json, time, numpy as np, pandas as pd, polars as pl
sys.path.insert(0, '/data/amlc/code')
from src.decode import decode_arrays  # noqa: E402
from src.train_matcher import one_parent  # noqa: E402
from src.metric import write_id_list_tsv  # noqa: E402
probs, run_dir, out_dir = sys.argv[1:4]; os.makedirs(out_dir, exist_ok=True); NJ = int(os.environ.get('NJ', 6)); T0 = time.time()
def log(*a): print(f'[+{time.time() - T0:5.0f}s]', *a, flush=True)
class D:
    def __init__(self, df):
        self.ids = df['s1_id'].to_numpy(); self.cids = df['cand_id'].to_numpy()
        self.s1c = pd.factorize(self.ids)[0]; self.pc = pd.factorize(self.cids)[0]
        self.cal = df['cal'].to_numpy().astype(np.float64); c = np.clip(self.cal, 1e-7, 1 - 1e-7); self.lg = np.log(c / (1 - c))
    def sel(self, s):
        p = self.cal if s == 0 else 1 / (1 + np.exp(-(self.lg + s)))
        r = decode_arrays(self.s1c, p, method='expected_f', min_prob=0.0, max_k=None, n_jobs=NJ)
        return one_parent(r.selected, self.pc, p)
def stats(ids, cids, sel, n_s1):
    d = pl.DataFrame({'s1_id': ids[sel], 'cand_id': cids[sel]})
    per = d.group_by('s1_id').agg(pl.len().alias('n'), pl.col('cand_id').str.starts_with('S2-').sum().alias('n2'),
                                  pl.col('cand_id').str.starts_with('S3-').sum().alias('n3'))
    ne = per.height
    return {'n_s1': n_s1, 'pairs': d.height, 'empty_share': round(1 - ne / n_s1, 5), 'matches_per_s1': round(d.height / n_s1, 4),
            'matches_per_nonempty': round(d.height / max(ne, 1), 4), 'S2_share_of_matches': round(float(per['n2'].sum()) / max(d.height, 1), 4),
            'P_no_S2': round(1 - per.filter(pl.col('n2') > 0).height / n_s1, 5), 'P_no_S3': round(1 - per.filter(pl.col('n3') > 0).height / n_s1, 5),
            'mean_S2_per_s1': round(float(per['n2'].sum()) / n_s1, 4), 'mean_S3_per_s1': round(float(per['n3'].sum()) / n_s1, 4)}
# ---- target: OOF decode of the same model
oof = pl.read_parquet(os.path.join(run_dir, 'oof.parquet'), columns=['s1_id', 'cand_id', 'cal'])
m = json.load(open(os.path.join(run_dir, 'metrics.json')))
n_eval = int(sum(m['eval_s1_by_country'].values())) if 'eval_s1_by_country' in m else oof['s1_id'].n_unique()
o = D(oof); so = o.sel(0.0); st_oof = stats(o.ids, o.cids, so, n_eval)
log('OOF decode (US/IN held-out, predicted):', st_oof, '| OOF S1 with rows', oof['s1_id'].n_unique(), 'evaluated', n_eval)
target = st_oof['empty_share']
# ---- France
fr = pl.read_parquet(probs)
t1f = pl.read_parquet('/data/amlc/exp26/mech/t1_france.parquet').sort('rn'); order = t1f['entity_id'].to_list(); n_fr = len(order)
f = D(fr); s0 = f.sel(0.0)
same = bool((s0 == fr['selected'].to_numpy()).all()); log('France s=0 reproduces src.predict selected:', same, int(s0.sum()), int(fr['selected'].sum()))
if not same: raise SystemExit('s=0 decode differs from src.predict; abort')
st0 = stats(f.ids, f.cids, s0, n_fr); log('France default (s=0):', st0)
def emp(s): return stats(f.ids, f.cids, f.sel(s), n_fr)['empty_share']
grid = {}
for s in (-10.0, -8.0, -6.0, -4.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
    grid[s] = emp(s) if s != 0 else st0['empty_share']; log(f'  grid s {s:+.2f} France empty {grid[s]:.5f} (target {target:.5f})')
ks = sorted(grid); br = [(a, b) for a, b in zip(ks[:-1], ks[1:]) if (grid[a] - target) * (grid[b] - target) <= 0]
if not br: raise SystemExit(f'no bracket for target {target} in grid {grid}')
lo, hi = min(br, key=lambda x: abs(x[0])); flo, fhi = grid[lo] - target, grid[hi] - target
for _ in range(14):
    mid = (lo + hi) / 2; fm = emp(mid) - target
    if flo * fm <= 0: hi, fhi = mid, fm
    else: lo, flo = mid, fm
s_best = lo if abs(flo) <= abs(fhi) else hi
sb = f.sel(s_best); stb = stats(f.ids, f.cids, sb, n_fr); log(f'France count-matched s {s_best:+.5f}:', stb)
pb = 1 / (1 + np.exp(-(f.lg + s_best))); rows = np.flatnonzero(sb); rows = rows[np.lexsort((-pb[rows], f.ids[rows]))]
pred = {}
for k, v in zip(f.ids[rows].tolist(), f.cids[rows].tolist()): pred.setdefault(k, []).append(v)
write_id_list_tsv(pred, os.path.join(out_dir, 'matching_results.tsv'), all_ids=order)
json.dump({'target_oof_empty_share': target, 's': s_best, 'grid': {str(k): v for k, v in grid.items()}, 'oof_decode': st_oof,
           'france_default': st0, 'france_count_matched': stb, 'run_dir': run_dir, 'probs': probs}, open(os.path.join(out_dir, 'shift.json'), 'w'), indent=1)
log('wrote', os.path.join(out_dir, 'matching_results.tsv'), 'and shift.json')
