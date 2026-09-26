"""exp26/llm_ce (box): consolidate the downloaded LLM-CE score parts into one file per input (s1_id, cand_id, llm_logit),
check they cover their input exactly (no missing, no duplicate rows), and report pair AUC on the labelled held-out sets
next to the bge-reranker-base CE scores of the same rows where they exist.
Usage: llm_consolidate.py"""
import glob, json, polars as pl
from sklearn.metrics import roc_auc_score
O = '/data/amlc/exp26/llm_ce'; R = '/data/amlc'
spec = {'fr_test': ('scores/prod/fr_test', 'hub/fr_test.parquet'), 'w50_oof': ('scores/prod/w50_oof', 'hub/w50_oof.parquet'),
        'us_in_heldout': ('scores/prod/us_in_heldout', f'{R}/ce/score_heldout.parquet'),
        'loco_us_model': ('scores/loco_us/loco_score', 'hub/loco_score.parquet'), 'loco_india_model': ('scores/loco_in/loco_score', 'hub/loco_score.parquet')}
rep = {}
s1c = pl.read_parquet(f'{R}/norm/s1.parquet', columns=['entity_id', 'country']).rename({'entity_id': 's1_id'}).unique('s1_id')
for name, (sdir, inp) in spec.items():
    fs = sorted(glob.glob(f'{O}/{sdir}/*.parquet')); sc = pl.concat([pl.read_parquet(f) for f in fs])
    ref = pl.read_parquet(inp if inp.startswith('/') else f'{O}/{inp}', columns=['s1_id', 'cand_id'])
    dup = sc.height - sc.unique(['s1_id', 'cand_id']).height; miss = ref.join(sc, on=['s1_id', 'cand_id'], how='anti').height
    extra = sc.join(ref, on=['s1_id', 'cand_id'], how='anti').height
    assert dup == 0 and miss == 0 and extra == 0 and sc['llm_logit'].null_count() == 0, (name, dup, miss, extra)
    out = f'{O}/scores/{name}.parquet'; sc.sort('s1_id', 'cand_id').write_parquet(out)
    rep[name] = {'file': out, 'rows': sc.height, 'parts': len(fs), 'logit_mean': round(float(sc['llm_logit'].mean()), 4)}
    print(name, rep[name], flush=True)
def aucs(sc, oof, extra=None):
    d = sc.join(pl.read_parquet(oof, columns=['s1_id', 'cand_id', 'label']), on=['s1_id', 'cand_id']).join(s1c, on='s1_id', how='left')
    if extra is not None: d = d.join(extra, on=['s1_id', 'cand_id'], how='left')
    r = {}
    for C in sorted(d['country'].unique().to_list()):
        x = d.filter(pl.col('country') == C); r[C] = {'rows': x.height, 'pos': int(x['label'].sum()), 'llm_auc': round(float(roc_auc_score(x['label'], x['llm_logit'])), 5)}
        if extra is not None and x['ce_logit'].null_count() == 0: r[C]['bge_base_auc'] = round(float(roc_auc_score(x['label'], x['ce_logit'])), 5)
    return r
sc = pl.read_parquet(rep['us_in_heldout']['file'])
bge = pl.scan_parquet(f'{R}/dense_ft_ce/train_cands_scored.parquet').select('s1_id', 'cand_id', pl.col('sim_ce').alias('ce_logit')).join(sc.lazy().select('s1_id', 'cand_id'), on=['s1_id', 'cand_id'], how='semi').collect()  # bge-reranker-base CE (sigmoid; same AUC)
rep['auc_us_in_heldout (ft route, lgb_dense_ft oof labels)'] = aucs(sc, f'{R}/models/lgb_dense_ft/oof.parquet', bge)
rep['auc_w50_oof (w50 route, lgb_dense_w50 oof labels)'] = aucs(pl.read_parquet(rep['w50_oof']['file']), f'{R}/models/lgb_dense_w50/oof.parquet')
print(json.dumps(rep, indent=1)); json.dump(rep, open(f'{O}/scores/summary.json', 'w'), indent=1)
