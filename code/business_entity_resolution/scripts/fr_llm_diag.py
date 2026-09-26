"""exp26/llm_ce France diagnostic (no labels; NOT a validation): how the production LLM cross-encoder (US+India-trained) scores
the France test pairs of our 0.9812 file (cmp/pf/matching_results_ce_USIN_refFR.tsv) vs teammate Anupam's 0.98186 file
(cmp/anupam_0982.tsv). Pairs are split into both / ours-only / Anupam-only; for each: share inside the LLM-scored rows
(France rows with cal > 1e-3 in the w50 or 1-fold route) and the LLM verdict (logit > 0, mean sigmoid).
Usage: fr_llm_diag.py SCORE_GLOB OUT_JSON"""
import sys, glob, json, polars as pl
R = '/data/amlc'; sg, out = sys.argv[1], sys.argv[2]
fr = pl.read_parquet(f'{R}/norm/t1.parquet', columns=['entity_id', 'country']).filter(pl.col('country').str.to_lowercase() == 'france').select(pl.col('entity_id').alias('s1_id'))
def pairs(f):
    d = pl.read_csv(f, separator='\t', schema_overrides={'source1_entity_id': pl.Utf8, 'matched_entity_ids': pl.Utf8})
    d = d.rename({'source1_entity_id': 's1_id'}).join(fr, on='s1_id', how='semi')
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids') \
            .rename({'matched_entity_ids': 'cand_id'}).with_columns(pl.col('cand_id').str.strip_chars()).filter(pl.col('cand_id') != '').unique()
o = pairs(f'{R}/cmp/pf/matching_results_ce_USIN_refFR.tsv').with_columns(pl.lit(True).alias('ours'))
a = pairs(f'{R}/cmp/anupam_0982.tsv').with_columns(pl.lit(True).alias('anupam'))
sc = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(sg))]).unique(['s1_id', 'cand_id'])
j = o.join(a, on=['s1_id', 'cand_id'], how='full', coalesce=True).with_columns(pl.col('ours').fill_null(False), pl.col('anupam').fill_null(False))
j = j.join(sc, on=['s1_id', 'cand_id'], how='left').with_columns((1 / (1 + (-pl.col('llm_logit')).exp())).alias('p'))
j = j.with_columns(pl.when(pl.col('ours') & pl.col('anupam')).then(pl.lit('both')).when(pl.col('ours')).then(pl.lit('ours_only')).otherwise(pl.lit('anupam_only')).alias('g'))
res = {'france_s1': fr.height, 'llm_scored_rows': sc.height,
       'groups': j.group_by('g').agg(pl.len().alias('pairs'), pl.col('llm_logit').is_not_null().mean().alias('llm_scored_share'),
                                     (pl.col('llm_logit') > 0).sum().alias('llm_pos'), (pl.col('llm_logit') > 0).mean().alias('llm_pos_share_of_scored'),
                                     pl.col('p').mean().alias('mean_p')).sort('g').to_dicts()}
# S1-level: how often the LLM's own decode (logit > 0 among scored rows) equals each file's set
llm = sc.filter(pl.col('llm_logit') > 0).select('s1_id', 'cand_id').with_columns(pl.lit(True).alias('llm'))
def agree(ref, name):
    x = ref.select('s1_id', 'cand_id').join(llm, on=['s1_id', 'cand_id'], how='full', coalesce=True)
    s = x.group_by('s1_id').agg(pl.col('llm').is_null().sum().alias('ref_not_llm'), pl.col('cand_id').len().alias('n'))
    return {f'{name}_pairs': ref.height, f'llm_pos_pairs': llm.height, f'{name}_pairs_llm_pos_share': round(ref.join(llm, on=['s1_id', 'cand_id']).height / ref.height, 4),
            f'llm_pos_pairs_in_{name}_share': round(llm.join(ref, on=['s1_id', 'cand_id']).height / llm.height, 4)}
res['agreement'] = {**agree(o, 'ours'), **agree(a, 'anupam')}
print(json.dumps(res, indent=1, default=str)); json.dump(res, open(out, 'w'), indent=1, default=str)
