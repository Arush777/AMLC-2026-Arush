"""Format rates of Frenchified vendor texts vs real French vendor records (address part after ' | ')."""
import re, polars as pl
R='/data/amlc'
REG=['hauts-de-france','nouvelle-aquitaine','pays de la loire']; DEP=['nord','pas-de-calais','gironde','loire-atlantique']
def rates(addrs, names):
    A=[a or '' for a in addrs]; n=len(A)
    return dict(region=sum(any(r in a.lower() for r in REG) for a in A)/n, dept=sum(any(re.search(r'\b'+re.escape(d)+r'\b', a.lower()) for d in DEP) for a in A)/n,
                empty=sum(not a.strip() for a in A)/n, upper=sum(a.isupper() for a in A)/n, nodeg=sum(bool(re.search(r'\bn[°o]\.?\s', a.lower())) for a in A)/n,
                hash=sum('#' in a for a in A)/n, france=sum(bool(re.search(r'\(?france\)?', (x or '').lower())) for x in names)/n)
v=pl.concat([pl.read_parquet(f'{R}/parquet/{t}.parquet') for t in ('t2','t3')]).filter(pl.col('country')=='France').sample(200000, seed=1)
fr=pl.read_parquet(f'{R}/ce/train_pairs_fr.parquet').sample(200000, seed=1)
fb=fr['text_b'].to_list(); fa=[x.split(' | ',1)[1] if ' | ' in x else '' for x in fb]; fn=[x.split(' | ',1)[0] for x in fb]
print('real French vendors :', {k: round(x,3) for k,x in rates(v['business_address'].to_list(), v['business_name'].to_list()).items()})
print('Frenchified records :', {k: round(x,3) for k,x in rates(fa, fn).items()})
