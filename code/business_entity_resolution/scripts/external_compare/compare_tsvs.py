"""Compare candidate submission files on the real test set (no labels): per-country pairs, empty rate, rows > 11,
France cross-city matches, and agreement (macro F0.5 of the file scored as if the other file were the truth) with
Anupam's 0.982 file and with submission 1 (0.965). Usage: compare_tsvs.py name=path ..."""
import sys, re, unicodedata, numpy as np, polars as pl
R = '/data/amlc'
t1 = pl.read_parquet(f'{R}/parquet/t1.parquet', columns=['entity_id', 'country', 'business_address']).rename({'entity_id': 's1_id'})
tv = pl.concat([pl.read_parquet(f'{R}/parquet/{t}.parquet', columns=['entity_id', 'business_address']) for t in ('t2', 't3')]).rename({'entity_id': 'cand_id', 'business_address': 'vaddr'})
CITIES = ['bordeaux', 'nantes', 'lille', 'tourcoing', 'dunkerque', 'roubaix', 'calais', 'nazaire', 'pessac', 'testedebuch', 'merignac', 'capferret', 'pornic', 'herblain', 'escoublac']
def na(s):
    s = unicodedata.normalize('NFKD', s or ''); s = ''.join(c for c in s if not unicodedata.combining(c)).lower(); return re.sub('[^a-z]', '', s)
fr = t1.filter(pl.col('country') == 'France')
fr = fr.with_columns(pl.col('business_address').map_elements(lambda a: next((k for k in CITIES if k in na(a)), None), return_dtype=pl.Utf8).alias('ck'))
def pairs(p):
    d = pl.read_csv(p, separator='\t', quote_char=None, infer_schema_length=0).rename({'source1_entity_id': 's1_id'})
    return d.with_columns(pl.col('matched_entity_ids').fill_null('').str.split(',')).explode('matched_entity_ids').rename({'matched_entity_ids': 'cand_id'}).filter(pl.col('cand_id') != '')
def agree(x, y):  # mean per-S1 F0.5 of x against y, overall and per country
    nx = x.group_by('s1_id').len().rename({'len': 'nx'}); ny = y.group_by('s1_id').len().rename({'len': 'ny'})
    ni = x.join(y, on=['s1_id', 'cand_id']).group_by('s1_id').len().rename({'len': 'ni'})
    e = t1.select('s1_id', 'country').join(nx, on='s1_id', how='left').join(ny, on='s1_id', how='left').join(ni, on='s1_id', how='left').fill_null(0)
    a, b, i = [e[c].to_numpy().astype(float) for c in ('nx', 'ny', 'ni')]
    with np.errstate(invalid='ignore', divide='ignore'):
        f = 1.25 * i / (1.25 * i + 0.25 * (b - i) + (a - i))
    f = np.where((a == 0) & (b == 0), 1.0, np.where((a == 0) | (b == 0) | (i == 0), 0.0, f))
    e = e.with_columns(pl.Series('f', f))
    return {'ALL': e['f'].mean(), **{c: e.filter(pl.col('country') == c)['f'].mean() for c in ('France', 'India', 'US')}}
AN = pairs(f'{R}/cmp/anupam_0982.tsv'); S1 = pairs(f'{R}/output_dense_1fold/matching_results.tsv')
print(f"{'file':26s} | pairs FR / IN / US             | empty% | >11 | FR cross-city | agree w/ Anupam ALL FR IN US        | agree w/ sub1 FR IN US")
for arg in sys.argv[1:]:
    name, path = arg.split('=', 1); x = pairs(path)
    xc = x.join(t1.select('s1_id', 'country'), on='s1_id')
    cnt = {c: xc.filter(pl.col('country') == c).height for c in ('France', 'India', 'US')}
    per = xc.group_by('s1_id').len(); over = per.filter(pl.col('len') > 11).height; empty = 100 * (1 - per.height / t1.height)
    xf = x.join(fr.select('s1_id', 'ck'), on='s1_id').filter(pl.col('ck').is_not_null()).join(tv, on='cand_id', how='left')
    va = xf['vaddr'].to_list(); ck = xf['ck'].to_list(); cross = 0
    for v, k in zip(va, ck):
        v = na(v)
        if v and k not in v and any(c in v for c in CITIES if c != k): cross += 1
    ga = agree(x, AN); gs = agree(x, S1)
    print(f"{name:26s} | {cnt['France']:>9,} {cnt['India']:>10,} {cnt['US']:>10,} | {empty:5.2f} | {over:3d} | {cross:>6,} ({100*cross/max(cnt['France'],1):.2f}%) | {ga['ALL']:.4f} {ga['France']:.4f} {ga['India']:.4f} {ga['US']:.4f} | {gs['France']:.4f} {gs['India']:.4f} {gs['US']:.4f}", flush=True)
