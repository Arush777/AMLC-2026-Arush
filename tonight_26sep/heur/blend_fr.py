"""France hedge blend (validated on the India rehearsal: 0.8/0.2 logit blend of the LLM fusion with the no-LLM fusion).
Usage: blend_fr.py OUT_SEL.parquet LLM_pair_probs.parquet NOLLM_pair_probs.parquet W_LLM [F6_SEL.parquet F6_MIN_P]
- decodes with the verbatim port of src/decode.py (exact expected-F0.5 subset per S1) + one parent per vendor;
- first checks that decoding the LLM member alone reproduces its own `selected` column;
- optional second opinion: add pairs selected by F6 whose blended p >= F6_MIN_P (vendor not already assigned)."""
import sys, numpy as np, polars as pl
sys.path.insert(0, '/home/arush/amlc_ws/agents/ideas/ensemble_integration_scratch')
import harness
out, a_path, b_path, w = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
f6_path = sys.argv[5] if len(sys.argv) > 5 else None; f6_min = float(sys.argv[6]) if len(sys.argv) > 6 else 0.3
A = pl.read_parquet(a_path, columns=['s1_id', 'cand_id', 'cal', 'selected']).rename({'cal': 'pa', 'selected': 'sel_a'})
B = pl.read_parquet(b_path, columns=['s1_id', 'cand_id', 'cal']).rename({'cal': 'pb'})
d = A.join(B, on=['s1_id', 'cand_id'], how='inner'); assert d.height == A.height == B.height, (A.height, B.height, d.height)
s1c, _ = harness.factorize(d['s1_id'].to_numpy()); vc, _ = harness.factorize(d['cand_id'].to_numpy()); E = int(s1c.max()) + 1
def decode(p):
    sel, k, ef = harness.decode_expected_f(s1c, p, E, n_jobs=16)
    return harness.one_parent_mask(sel, vc, p), ef
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
pa = d['pa'].to_numpy().astype(np.float64); pb = d['pb'].to_numpy().astype(np.float64)
sa, _ = decode(pa); own = d['sel_a'].to_numpy()
print(f'decoder check on the LLM member: reproduced {int((sa & own).sum()):,} of {int(own.sum()):,} own selections; extra {int((sa & ~own).sum()):,}, missing {int((~sa & own).sum()):,}')
p = 1 / (1 + np.exp(-(w * lg(pa) + (1 - w) * lg(pb))))
s, ef = decode(p)
res = d.select('s1_id', 'cand_id').with_columns(pl.Series('p', p), pl.Series('sel', s))
sel = res.filter('sel').select('s1_id', 'cand_id', 'p')
print(f'blend w={w}: {sel.height:,} France pairs ({sel.height / 259452:.3f}/S1), changed vs LLM member: +{int((s & ~own).sum()):,} / -{int((~s & own).sum()):,}; decoder expected F0.5 {ef.mean():.5f}')
if f6_path:
    f6 = pl.read_parquet(f6_path).select('s1_id', 'cand_id')
    cand = res.join(f6, on=['s1_id', 'cand_id']).filter(~pl.col('sel') & (pl.col('p') >= f6_min)).sort('p', descending=True)
    cand = cand.join(sel.select('cand_id'), on='cand_id', how='anti').unique('cand_id', keep='first')
    print(f'second opinion: F6-selected pairs not in the blend with p >= {f6_min}: {cand.height:,} added (mean p {cand["p"].mean():.3f})')
    sel = pl.concat([sel, cand.select('s1_id', 'cand_id', 'p')])
sel.write_parquet(out); print('wrote', out, sel.height)
